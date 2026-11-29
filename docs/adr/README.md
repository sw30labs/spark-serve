# Architecture decisions

The initial records describe shipped code at `585eeeb` and existing runbooks;
later records and amendments cover subsequent changes.
Dates below are record dates, not reconstructed approval dates. All are accepted.

| ADR | Decision |
|---|---|
| [0001](0001-native-app-cli.md) | One native app; Python owns remote operations |
| [0002](0002-node-allocations.md) | Physical nodes, logical allocations, separate client selection |
| [0003](0003-fenced-lifecycle.md) | Serialize and fence lifecycle transitions |
| [0004](0004-recipe-preparation.md) | Prepare recipes before disrupting workloads |
| [0005](0005-yue-worker-boundary.md) | Spark Serve admits YuE workers; Artist Twin owns jobs |
| [0006](0006-ephemeral-telemetry.md) | Temporary collectors and explicit metric semantics |
| [0007](0007-inference-benchmark-method.md) | Bounded inference tests with server token accounting |
| [0008](0008-benchmark-leases.md) | Revocable benchmark leases cover physical hosts |
| [0009](0009-yue-capacity-experiments.md) | Isolate YuE capacity experiments from production |
| [0010](0010-nim-backend.md) | Run NIM through the existing fenced controller |
| [0011](0011-tensorfold-recipe.md) | Add TensorFold as a separate managed recipe |
| [0012](0012-host-poweroff.md) | Power off both Sparks through the fenced CLI |
| [0013](0013-strix-halo-pair.md) | Keep the Strix Halo pair consistent from the Mac |
| [0014](0014-glm53-tensorfold-bf5f945.md) | Re-vendor GLM TensorFold to recipe bf5f945, keep its weights |
| [0015](0015-remove-native-benchmarks-tab.md) | Remove the native Benchmarks tab; benchmarks stay in the CLI |
| [0016](0016-superdeepseek-entry-script.md) | Start SuperDeepseek through a pinned in-container entry script |
| [0016](0016-flint-nvfp4-single-spark.md) | Prepare Flint from the official NVFP4 GGUF on one Spark (number collides with the SuperDeepseek 0016; kept as filed) |
| [0017](0017-batch-card-only-entries.md) | Show batch jobs as card-only catalog entries (superseded for runnable entries by 0018) |
| [0018](0018-batch-jobs-spark-side-restore.md) | Run batch entries (Pika H3 Flex) with validate-before-stop and a Spark-side restore |
| [0019](0019-strix-always-on-services.md) | Show always-on Strix services (systemd, outside halo-ctl) and leave their box alone |
| [0020](0020-macos-splash-tab.md) | Serve this Mac Studio's Splash models on their own ports and never touch oMLX on :8000 |

Keep ADRs short: context, decision, trade-off, evidence. Amend clarifications in
place. For a changed decision, add a new numbered ADR and link the superseded
record both ways. Keep commands, measurements, and model-specific fixes in runbooks.
