"""Complete pipeline runner."""

import json
import sys
import time
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def run_pipeline(
    use_synthetic: bool = True,
    run_training: bool = True,
    run_evaluation: bool = True,
    run_export: bool = True,
    run_tests: bool = False,
):
    """Run the complete ML pipeline."""
    from src.utils.config import load_config
    from src.utils.logging import logger
    from src.utils.seed import set_seed
    from src.utils.hardware import detect_hardware

    logger.info("=" * 60)
    logger.info("REFRIGERATOR ITEMS CLASSIFICATION PIPELINE")
    logger.info("=" * 60)

    # Set seed
    config = load_config("model")
    set_seed(config["training"]["seed"])

    # Detect hardware
    hw = detect_hardware()
    logger.info(f"Device: {hw.device}")
    logger.info(f"CPU cores: {hw.cpu_count}")
    if hw.has_gpu:
        logger.info(f"GPU: {hw.gpu_name}")

    # Step 1: Dataset Preparation
    logger.info("\n--- Step 1: Dataset Preparation ---")
    if use_synthetic:
        from src.data.create_synthetic import SyntheticDataGenerator
        generator = SyntheticDataGenerator()
        dataset_metadata = generator.create_synthetic_dataset(
            num_classes=33,  # 30 food + 3 custom
            images_per_class_train=40,
            images_per_class_test=15,
        )
    else:
        from src.data.download import DataDownloader
        downloader = DataDownloader()
        dataset_metadata = downloader.download_all()

        from src.data.prepare import DataPreparator
        preparator = DataPreparator()
        food101_data = preparator.prepare_food101()
        class_mapping = preparator.create_class_mapping(food101_data)

    logger.info("Dataset preparation complete!")

    # Step 2: Training
    if run_training:
        logger.info("\n--- Step 2: Model Training ---")
        from src.training.train import Trainer

        # Load class mapping
        mapping_path = Path(load_config("paths")["metadata_dir"]) / "class_mapping.json"
        with open(mapping_path, "r") as f:
            class_mapping = json.load(f)

        num_classes = class_mapping["num_classes"]

        # Stage 1: Feature extraction
        logger.info("\n=== Stage 1: Feature Extraction ===")
        trainer = Trainer(model_name="resnet50", stage="stage1")
        trainer.num_classes = num_classes
        trainer.class_to_idx = class_mapping.get("class_to_idx", {})

        trainer.load_data()
        trainer.build_model()
        history_s1 = trainer.train()
        trainer.save_model()

        # Stage 2: Fine-tuning (only if we have a good Stage 1 result)
        logger.info("\n=== Stage 2: Fine-Tuning ===")
        trainer_s2 = Trainer(model_name="resnet50", stage="stage2")
        trainer_s2.num_classes = num_classes
        trainer_s2.class_to_idx = class_mapping.get("class_to_idx", {})

        trainer_s2.load_data()
        trainer_s2.build_model()

        # Load best Stage 1 model
        best_s1_path = Path(load_config("paths")["checkpoints_dir"]) / "resnet50_stage1_best.keras"
        if best_s1_path.exists():
            import tensorflow as tf
            s1_model = tf.keras.models.load_model(str(best_s1_path))
            trainer_s2.model.model = s1_model

            # Unfreeze backbone for fine-tuning
            unfreeze_from = config["model"]["fine_tuning"]["unfreeze_from_layer"]
            trainer_s2.model.unfreeze_backbone(from_layer=unfreeze_from)

            # Recompile with lower learning rate
            trainer_s2.model.compile(
                optimizer="adam",
                learning_rate=config["model"]["fine_tuning"]["learning_rate"],
            )

            history_s2 = trainer_s2.train()
            trainer_s2.save_model()

    # Step 3: Evaluation
    if run_evaluation:
        logger.info("\n--- Step 3: Model Evaluation ---")
        from src.evaluation.evaluate import ModelEvaluationPipeline

        # Find best model
        checkpoints_dir = Path(load_config("paths")["checkpoints_dir"])
        best_model = None
        for pattern in ["resnet50_stage2_best.keras", "resnet50_stage1_best.keras"]:
            model_path = checkpoints_dir / pattern
            if model_path.exists():
                best_model = model_path
                break

        if best_model is None:
            # Use the saved model
            models_dir = Path(load_config("paths")["models_dir"])
            for pattern in ["resnet50_stage1.keras", "resnet50_stage2.keras"]:
                model_path = models_dir / pattern
                if model_path.exists():
                    best_model = model_path
                    break

        if best_model is not None:
            eval_pipeline = ModelEvaluationPipeline(best_model)
            eval_results = eval_pipeline.run()
        else:
            logger.warning("No trained model found for evaluation")

    # Step 4: Export
    if run_export and run_training:
        logger.info("\n--- Step 4: Model Export ---")
        from src.deployment.export import ModelExporter

        if best_model is not None:
            import tensorflow as tf
            model = tf.keras.models.load_model(str(best_model))

            exporter = ModelExporter()
            export_results = exporter.export_all(model, name="final_resnet50")

            logger.info("\nExport Summary:")
            for fmt, info in export_results.items():
                if isinstance(info, dict) and "size_mb" in info:
                    logger.info(f"  {fmt}: {info['size_mb']:.2f} MB")

    # Step 5: Run Tests
    if run_tests:
        logger.info("\n--- Step 5: Running Tests ---")
        import subprocess
        result = subprocess.run(
            [str(Path("E:/Building_an_AI_Classification_Model_for_Refrigerator_Items/.venv/Scripts/python.exe")),
             "-m", "pytest", "tests/", "-v", "--tb=short"],
            cwd=str(project_root),
            capture_output=False,
        )

    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    run_pipeline(
        use_synthetic=True,
        run_training=True,
        run_evaluation=True,
        run_export=True,
        run_tests=False,
    )
