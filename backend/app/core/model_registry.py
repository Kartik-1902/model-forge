import mlflow
from mlflow.exceptions import MlflowException

from sqlalchemy.exc import IntegrityError, MultipleResultsFound
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func


from app.db.models import RegisteredModel
from app.tasks.registry import get_registry
from app.core.model_card import generate_model_card, ModelStage

class ModelRegistry:
    def __init__(self, session: AsyncSession):
        self._session = session

    async def register_model(self, run_id: str, model_name: str, task_name: str, registered_by: str) -> RegisteredModel:
        try:
            run = mlflow.get_run(run_id)
        except MlflowException as e:
            raise ValueError(f"MLflow Run not found: {str(e)}")
            

        if run.data.params.get("pipeline_passed") != 'True':
            raise ValueError("Model did not pass evaluation and cannot be registered.")

        # We only need to resolve the framework once, it doesn't change on retry
        task_registry = get_registry()
        task_def = task_registry.get_task(task_name)
        model_cls = task_registry.get_model(task_name, model_name)
        framework = model_cls(task_def).framework

        MAX_RETRIES = 3
        for attempt in range(MAX_RETRIES):
            query = select(func.max(RegisteredModel.version)).where(
                RegisteredModel.model_name == model_name,
                RegisteredModel.task_name == task_name
            )

            result = await self._session.execute(query)
            current_max = result.scalar_one_or_none()
            next_version = (current_max or 0) + 1

            # Generate card dynamically so the version is strictly tied to the attempt
            card = generate_model_card(
                run_id=run_id,
                model_name=model_name,
                task_name=task_name,
                version=next_version,
                registered_by=registered_by,
                task_def=task_def,
                framework=framework
            )

            db_model = RegisteredModel(
                model_name=model_name,
                task_name=task_name,
                version=next_version,
                stage=ModelStage.STAGING,
                model_card=card.model_dump(mode="json"),
                mlflow_run_id=run_id,
                registered_by=registered_by
            )

            self._session.add(db_model)

            try:
                await self._session.commit()
                await self._session.refresh(db_model)
                return db_model
            except IntegrityError as e:
                # Always rollback a failed transaction immediately
                await self._session.rollback()
                
                # NARROW check: Only retry if it was exactly the version collision
                if e.orig and "uq_model_version" in str(e.orig):
                    if attempt == MAX_RETRIES - 1:
                        raise ValueError(f"Failed to register model due to high concurrent collisions after {MAX_RETRIES} attempts.")
                    continue  # Loop again and recompute everything
                
                # If it's any other integrity error (e.g. foreign key, not null), fail immediately
                raise
    
    async def promote_model(self, task_name: str, model_name: str, version: int, target_stage: ModelStage) -> RegisteredModel:
        
        # 1. Find the target model
        query = select(RegisteredModel).where(
            RegisteredModel.task_name == task_name,
            RegisteredModel.model_name == model_name,
            RegisteredModel.version == version
        )
        result = await self._session.execute(query)
        target_model = result.scalar_one_or_none()

        if not target_model:
            raise ValueError(f"Model version {version} not found for {task_name}/{model_name}")

        current_stage = ModelStage(target_model.stage)

        # If it's already in the target stage, reject (redundant) or do nothing? User requested: "STAGING -> STAGING rejected"
        if current_stage == target_stage:
            raise ValueError(f"Model is already in {target_stage.value}")

        # Enforce transition matrix
        valid_transitions = {
            (ModelStage.STAGING, ModelStage.PRODUCTION),
            (ModelStage.STAGING, ModelStage.ARCHIVED),
            (ModelStage.PRODUCTION, ModelStage.ARCHIVED)
        }
        
        if (current_stage, target_stage) not in valid_transitions:
            raise ValueError(f"Invalid transition from {current_stage.value} to {target_stage.value}")

        # 2. Handle Production Swap
        if target_stage == ModelStage.PRODUCTION:
            prod_query = select(RegisteredModel).where(
                RegisteredModel.task_name == task_name,
                RegisteredModel.model_name == model_name,
                RegisteredModel.stage == ModelStage.PRODUCTION
            )
            prod_result = await self._session.execute(prod_query)
            
            try:
                current_prod = prod_result.scalar_one_or_none()
            except MultipleResultsFound:
                raise ValueError("Database corruption: Multiple Production models found.")

            if current_prod:
                current_prod.stage = ModelStage.ARCHIVED
                await self._session.flush()

            target_model.promoted_at = func.now()

        # 3. Promote the target model
        target_model.stage = target_stage

        # 4. Commit atomic transaction with concurrency check
        try:
            await self._session.commit()
            await self._session.refresh(target_model)
            return target_model
        except IntegrityError as e:
            await self._session.rollback()
            if e.orig and "ix_one_production_per_model" in str(e.orig):
                raise ValueError("Another version was promoted to Production concurrently. Please try again.")
            raise
    
    async def rollback_to_previous(self, task_name: str, model_name: str) -> RegisteredModel:
        """Rollback to the most recent previously-Production version."""

        # 1. Find the current Production model
        prod_query = select(RegisteredModel).where(
            RegisteredModel.task_name == task_name,
            RegisteredModel.model_name == model_name,
            RegisteredModel.stage == ModelStage.PRODUCTION
        )
        prod_result = await self._session.execute(prod_query)

        try:
            current_prod = prod_result.scalar_one_or_none()
        except MultipleResultsFound:
            raise ValueError("Database corruption: Multiple Production models found.")

        # 2. Find the most recent previously-Production archived version
        fallback_query = select(RegisteredModel).where(
            RegisteredModel.task_name == task_name,
            RegisteredModel.model_name == model_name,
            RegisteredModel.stage == ModelStage.ARCHIVED,
            RegisteredModel.promoted_at.is_not(None)
        ).order_by(RegisteredModel.promoted_at.desc())

        fallback_result = await self._session.execute(fallback_query)
        target_model = fallback_result.scalars().first()

        if not target_model:
            raise ValueError(f"No previously-Production version found for {task_name}/{model_name} to rollback to")

        # 3. Atomic swap: demote current, flush, then promote target
        if current_prod:
            current_prod.stage = ModelStage.ARCHIVED
            await self._session.flush()

        target_model.stage = ModelStage.PRODUCTION
        target_model.promoted_at = func.now()

        # 4. Commit with concurrency check
        try:
            await self._session.commit()
            await self._session.refresh(target_model)
            return target_model
        except IntegrityError as e:
            await self._session.rollback()
            if e.orig and "ix_one_production_per_model" in str(e.orig):
                raise ValueError("Another version was promoted to Production concurrently. Please try again.")
            raise

    async def rollback_to_version(self, task_name: str, model_name: str, target_version: int) -> RegisteredModel:
        """Rollback to a specific historical version that was previously in Production."""

        # 1. Find the requested version
        target_query = select(RegisteredModel).where(
            RegisteredModel.task_name == task_name,
            RegisteredModel.model_name == model_name,
            RegisteredModel.version == target_version
        )
        target_result = await self._session.execute(target_query)
        target_model = target_result.scalar_one_or_none()

        if not target_model:
            raise ValueError(f"Model version {target_version} not found for {task_name}/{model_name}")

        # 2. Validate: must be Archived and must have been Production before
        current_stage = ModelStage(target_model.stage)
        if current_stage != ModelStage.ARCHIVED:
            raise ValueError(f"Version {target_version} is in {current_stage.value}, not Archived. Cannot rollback.")

        if target_model.promoted_at is None:
            raise ValueError(f"Version {target_version} was never in Production. Use promote_model() instead.")

        # 3. Find the current Production model
        prod_query = select(RegisteredModel).where(
            RegisteredModel.task_name == task_name,
            RegisteredModel.model_name == model_name,
            RegisteredModel.stage == ModelStage.PRODUCTION
        )
        prod_result = await self._session.execute(prod_query)

        try:
            current_prod = prod_result.scalar_one_or_none()
        except MultipleResultsFound:
            raise ValueError("Database corruption: Multiple Production models found.")

        # 4. Atomic swap: demote current, flush, then promote target
        if current_prod:
            current_prod.stage = ModelStage.ARCHIVED
            await self._session.flush()

        target_model.stage = ModelStage.PRODUCTION
        target_model.promoted_at = func.now()

        # 5. Commit with concurrency check
        try:
            await self._session.commit()
            await self._session.refresh(target_model)
            return target_model
        except IntegrityError as e:
            await self._session.rollback()
            if e.orig and "ix_one_production_per_model" in str(e.orig):
                raise ValueError("Another version was promoted to Production concurrently. Please try again.")
            raise

    async def get_production_model(self, task_name: str, model_name: str) -> RegisteredModel | None:
        query = select(RegisteredModel).where(
            RegisteredModel.task_name == task_name,
            RegisteredModel.model_name == model_name,
            RegisteredModel.stage == ModelStage.PRODUCTION
        )
        result = await self._session.execute(query)
        return result.scalar_one_or_none()

    async def list_versions(
        self,
        task_name: str,
        model_name: str,
        skip: int = 0,
        limit: int = 100
    ) -> list[RegisteredModel]:
        query = select(RegisteredModel).where(
            RegisteredModel.task_name == task_name,
            RegisteredModel.model_name == model_name
        ).order_by(RegisteredModel.version.desc()).offset(skip).limit(limit)
        result = await self._session.execute(query)
        return list(result.scalars().all())

    async def list_models(
        self,
        task_name: str | None = None,
        stage: ModelStage | None = None,
        skip: int = 0,
        limit: int = 100
    ) -> list[RegisteredModel]:
        query = select(RegisteredModel)
        if task_name:
            query = query.where(RegisteredModel.task_name == task_name)
        if stage:
            query = query.where(RegisteredModel.stage == stage)
        
        query = query.order_by(
            RegisteredModel.task_name,
            RegisteredModel.model_name,
            RegisteredModel.version.desc()
        ).offset(skip).limit(limit)
        
        result = await self._session.execute(query)
        return list(result.scalars().all())

    async def get_model_card(self, task_name: str, model_name: str, version: int) -> dict:
        query = select(RegisteredModel.model_card).where(
            RegisteredModel.task_name == task_name,
            RegisteredModel.model_name == model_name,
            RegisteredModel.version == version
        )
        result = await self._session.execute(query)
        card = result.scalar_one_or_none()
        if card is None:
            raise ValueError(f"Model version {version} not found for {task_name}/{model_name}")
        return card