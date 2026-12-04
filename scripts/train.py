"""Train the packaged candidate using explicit training and validation cohorts."""
import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--mri-dir")
    parser.add_argument("--feature-dir")
    parser.add_argument("--output")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume-checkpoint")
    parser.add_argument("--validate-config", action="store_true")
    args = parser.parse_args()
    from mcminet.config import build_model, load_config, require_candidate

    config = load_config(args.config)
    require_candidate(config)
    if args.validate_config:
        print(json.dumps(config, indent=2))
        return
    if not all((args.manifest, args.mri_dir, args.feature_dir, args.output)):
        parser.error("training requires --manifest, --mri-dir, --feature-dir and --output")
    from torch.utils.data import DataLoader
    from mcminet.data.class_aware_batch_sampler import ClassAwareBatchSampler
    from mcminet.data.real_data_manifest import load_patient_manifest
    from mcminet.data.release_inputs import cache_identity, encoder_sha256, fixed_encoder, prepared_dataset
    from mcminet.data.variable_mri_collate import variable_mri_collate
    from mcminet.training.formal_training_driver import ModelInputs, run_training
    from mcminet.training.reproducibility import seeded_generator
    from mcminet.training.scientific_cohorts import CohortLoader
    from mcminet.training.scientific_protocol import ScientificTrainingProtocol, validate_role

    protocol = ScientificTrainingProtocol(config)
    seed = protocol.primary_seed if args.seed is None else args.seed
    role = "PRIMARY" if seed == protocol.primary_seed else "ROBUSTNESS"
    validate_role(role, seed)
    generator = seeded_generator(seed)
    records = load_patient_manifest(args.manifest)
    if {record.cohort for record in records} != {"TRAIN", "INTERNAL_VALIDATION"}:
        parser.error("the training manifest must contain TRAIN and INTERNAL_VALIDATION only")
    encoder = fixed_encoder()
    digest = encoder_sha256()

    def make_cohort(cohort_role):
        selected = tuple(record for record in records if record.cohort == cohort_role)
        dataset = prepared_dataset(selected, mri_dir=args.mri_dir, feature_dir=args.feature_dir,
                                   encoder=encoder, digest=digest)
        kwargs = dict(collate_fn=variable_mri_collate, generator=generator)
        if cohort_role == "TRAIN":
            kwargs["batch_sampler"] = ClassAwareBatchSampler(
                dataset.labels, protocol.batch_size, generator=generator)
        else:
            kwargs["batch_size"] = protocol.batch_size
        roster = tuple((record.patient_id, record.label) for record in selected)
        return CohortLoader(DataLoader(dataset, **kwargs), cohort_role, roster, protocol.batch_size)

    run_training(
        model_factory=lambda: ModelInputs(build_model(config), cache_identity(encoder, digest)),
        train=make_cohort("TRAIN"), validation=make_cohort("INTERNAL_VALIDATION"),
        output_directory=args.output, role=role, seed=seed, device=args.device,
        protocol=protocol, generator=generator, resume_checkpoint=args.resume_checkpoint,
    )


if __name__ == "__main__":
    main()
