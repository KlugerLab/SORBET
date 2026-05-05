# Command Path Resolution

Generated UTC: `2026-05-05T16:58:41.626978+00:00`

## Docker Mount Evidence

The successful model-search audit documents the launch mount:

- `-v /home/shay/SORBET:/workspace`

Therefore `/workspace/data/CosMx/graphs` resolves to `/home/shay/SORBET/data/CosMx/graphs` for that run, not to `/banach1/joe/projects/SORBET/data/CosMx/graphs`.

## Related Log Files

- `outputs/model_search_10x5_docker/EXTERNAL_REPRO_PROVENANCE_REPORT.md`
- `outputs/model_search_10x5_docker/experiment_logs/final/uncertainty_heuristic_final_repeat_0.log`
- `outputs/model_search_10x5_docker/experiment_logs/final/uncertainty_heuristic_final_repeat_1.log`
- `outputs/model_search_10x5_docker/experiment_logs/final/uncertainty_heuristic_final_repeat_2.log`
- `outputs/model_search_10x5_docker/experiment_logs/final/uncertainty_heuristic_final_repeat_3.log`
- `outputs/model_search_10x5_docker/experiment_logs/final/uncertainty_heuristic_final_repeat_4.log`
- `outputs/model_search_10x5_docker/experiment_logs/final/uncertainty_heuristic_final_repeat_5.log`
- `outputs/model_search_10x5_docker/experiment_logs/final/uncertainty_heuristic_final_repeat_6.log`
- `outputs/model_search_10x5_docker/experiment_logs/final/uncertainty_heuristic_final_repeat_7.log`
- `outputs/model_search_10x5_docker/experiment_logs/final/uncertainty_heuristic_final_repeat_8.log`
- `outputs/model_search_10x5_docker/experiment_logs/final/uncertainty_heuristic_final_repeat_9.log`
- `outputs/model_search_10x5_docker/experiment_logs/pipeline.log`
- `outputs/model_search_10x5_docker/final_summary.csv`
- `outputs/model_search_10x5_docker/manifest.json`
- `outputs/model_search_10x5_docker/reproduction_bundle/EXTERNAL_REPRO_PROVENANCE_REPORT.md`
- `outputs/model_search_10x5_docker/reproduction_bundle/commands/COMMANDS.md`
- `outputs/model_search_10x5_docker/reproduction_bundle/logs/pipeline.log`
- `outputs/model_search_10x5_docker/reproduction_bundle/logs/uncertainty_heuristic_final_repeat_0.log`
- `outputs/model_search_10x5_docker/reproduction_bundle/metrics/final_summary.csv`
- `outputs/model_search_10x5_docker/reproduction_bundle/metrics/graph_predictions.csv`
- `outputs/model_search_10x5_docker/reproduction_bundle/metrics/per_fold_metrics.csv`
- `outputs/model_search_10x5_docker/reproduction_bundle/metrics/subgraph_predictions.csv`
- `outputs/model_search_10x5_docker/reproduction_bundle/provenance/bundle_checksums.csv`
- `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`
- `outputs/model_search_10x5_docker/reproduction_bundle/provenance/manifest_snapshot.json`
- `outputs/model_search_10x5_docker/tmp_audit_graph_predictions.csv`
- `outputs/model_search_10x5_docker/tmp_audit_metrics.csv`
- `outputs/model_search_10x5_docker/tmp_audit_subgraph_predictions.csv`

## Parsed Commands

### `outputs/model_search_10x5_docker/experiment_logs/final/uncertainty_heuristic_final_repeat_0.log`

- command: `/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/uncertainty_heuristic.json --output_dirname uncertainty_heuristic_final --repeat 0 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f0g2_ef9b0fd1c9 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/uncertainty_heuristic.json --no_validation`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `True`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/experiment_logs/final/uncertainty_heuristic_final_repeat_1.log`

- command: `/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/uncertainty_heuristic.json --output_dirname uncertainty_heuristic_final --repeat 1 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f1g0_e23dca1424 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/uncertainty_heuristic.json --no_validation`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `True`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/experiment_logs/final/uncertainty_heuristic_final_repeat_2.log`

- command: `/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/uncertainty_heuristic.json --output_dirname uncertainty_heuristic_final --repeat 2 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f2g1_5238f077bc --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/uncertainty_heuristic.json --no_validation`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `True`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/experiment_logs/final/uncertainty_heuristic_final_repeat_3.log`

- command: `/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/uncertainty_heuristic.json --output_dirname uncertainty_heuristic_final --repeat 3 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f3g6_022bcbc257 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/uncertainty_heuristic.json --no_validation`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `True`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/experiment_logs/final/uncertainty_heuristic_final_repeat_4.log`

- command: `/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/uncertainty_heuristic.json --output_dirname uncertainty_heuristic_final --repeat 4 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f4g5_507cb971b7 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/uncertainty_heuristic.json --no_validation`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `True`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/experiment_logs/final/uncertainty_heuristic_final_repeat_5.log`

- command: `/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/uncertainty_heuristic.json --output_dirname uncertainty_heuristic_final --repeat 5 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f5g4_7fa405a3e0 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/uncertainty_heuristic.json --no_validation`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `True`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/experiment_logs/final/uncertainty_heuristic_final_repeat_6.log`

- command: `/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/uncertainty_heuristic.json --output_dirname uncertainty_heuristic_final --repeat 6 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f6g2_5305ba9f39 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/uncertainty_heuristic.json --no_validation`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `True`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/experiment_logs/final/uncertainty_heuristic_final_repeat_7.log`

- command: `/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/uncertainty_heuristic.json --output_dirname uncertainty_heuristic_final --repeat 7 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f7g7_c1af84844f --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/uncertainty_heuristic.json --no_validation`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `True`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/experiment_logs/final/uncertainty_heuristic_final_repeat_8.log`

- command: `/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/uncertainty_heuristic.json --output_dirname uncertainty_heuristic_final --repeat 8 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f8g3_d69db19c2d --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/uncertainty_heuristic.json --no_validation`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `True`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/experiment_logs/final/uncertainty_heuristic_final_repeat_9.log`

- command: `/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/uncertainty_heuristic.json --output_dirname uncertainty_heuristic_final --repeat 9 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f9g6_aa04ad6dbb --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/uncertainty_heuristic.json --no_validation`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `True`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/logs/uncertainty_heuristic_final_repeat_0.log`

- command: `/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/uncertainty_heuristic.json --output_dirname uncertainty_heuristic_final --repeat 0 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f0g2_ef9b0fd1c9 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/uncertainty_heuristic.json --no_validation`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `True`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/dispersion_shrinkage.json --output_dirname dispersion_shrinkage_final --repeat 0 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f0g0_43ae7e9a01 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/dispersion_shrinkage.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/dispersion_shrinkage.json --output_dirname dispersion_shrinkage_final --repeat 1 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f1g1_2c7114ee74 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/dispersion_shrinkage.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/dispersion_shrinkage.json --output_dirname dispersion_shrinkage_final --repeat 2 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f2g2_e6be58bd3c --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/dispersion_shrinkage.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/dispersion_shrinkage.json --output_dirname dispersion_shrinkage_final --repeat 3 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f3g3_0d1f3303bb --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/dispersion_shrinkage.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/dispersion_shrinkage.json --output_dirname dispersion_shrinkage_final --repeat 4 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f4g4_ee47950f89 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/dispersion_shrinkage.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/dispersion_shrinkage.json --output_dirname dispersion_shrinkage_final --repeat 5 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f5g5_df026b8967 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/dispersion_shrinkage.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/dispersion_shrinkage.json --output_dirname dispersion_shrinkage_final --repeat 6 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f6g6_af61b1c464 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/dispersion_shrinkage.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/dispersion_shrinkage.json --output_dirname dispersion_shrinkage_final --repeat 7 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f7g7_028974a5c0 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/dispersion_shrinkage.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/dispersion_shrinkage.json --output_dirname dispersion_shrinkage_final --repeat 8 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f8g7_27d8102a7e --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/dispersion_shrinkage.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/dispersion_shrinkage.json --output_dirname dispersion_shrinkage_final --repeat 9 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f9g3_ae848f70c9 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/dispersion_shrinkage.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/subgraph_attention.json --output_dirname subgraph_attention_final --repeat 0 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f0g0_00a9f5dfb5 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/subgraph_attention.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/subgraph_attention.json --output_dirname subgraph_attention_final --repeat 1 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f1g1_abfe76d832 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/subgraph_attention.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/subgraph_attention.json --output_dirname subgraph_attention_final --repeat 2 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f2g5_e07661b46e --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/subgraph_attention.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/subgraph_attention.json --output_dirname subgraph_attention_final --repeat 3 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f3g4_60aa7550d8 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/subgraph_attention.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/subgraph_attention.json --output_dirname subgraph_attention_final --repeat 4 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f4g7_8c20fbb2b4 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/subgraph_attention.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/subgraph_attention.json --output_dirname subgraph_attention_final --repeat 5 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f5g2_774b9fb53d --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/subgraph_attention.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/subgraph_attention.json --output_dirname subgraph_attention_final --repeat 6 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f6g3_f8296876f8 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/subgraph_attention.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/subgraph_attention.json --output_dirname subgraph_attention_final --repeat 7 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f7g6_80c7b3c720 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/subgraph_attention.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/subgraph_attention.json --output_dirname subgraph_attention_final --repeat 8 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f8g7_d2b31debed --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/subgraph_attention.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/subgraph_attention.json --output_dirname subgraph_attention_final --repeat 9 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f9g2_bcf53d28f1 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/subgraph_attention.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/uncertainty_heuristic.json --output_dirname uncertainty_heuristic_final --repeat 0 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f0g2_ef9b0fd1c9 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/uncertainty_heuristic.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/uncertainty_heuristic.json --output_dirname uncertainty_heuristic_final --repeat 1 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f1g0_e23dca1424 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/uncertainty_heuristic.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/uncertainty_heuristic.json --output_dirname uncertainty_heuristic_final --repeat 2 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f2g1_5238f077bc --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/uncertainty_heuristic.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/uncertainty_heuristic.json --output_dirname uncertainty_heuristic_final --repeat 3 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f3g6_022bcbc257 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/uncertainty_heuristic.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/uncertainty_heuristic.json --output_dirname uncertainty_heuristic_final --repeat 4 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f4g5_507cb971b7 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/uncertainty_heuristic.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/uncertainty_heuristic.json --output_dirname uncertainty_heuristic_final --repeat 5 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f5g4_7fa405a3e0 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/uncertainty_heuristic.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/uncertainty_heuristic.json --output_dirname uncertainty_heuristic_final --repeat 6 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f6g2_5305ba9f39 --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/uncertainty_heuristic.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/uncertainty_heuristic.json --output_dirname uncertainty_heuristic_final --repeat 7 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f7g7_c1af84844f --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/uncertainty_heuristic.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/uncertainty_heuristic.json --output_dirname uncertainty_heuristic_final --repeat 8 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f8g3_d69db19c2d --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/uncertainty_heuristic.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

### `outputs/model_search_10x5_docker/reproduction_bundle/provenance/final_command_audit.json`

- command: `"command": "/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py --graphs_dir /workspace/data/CosMx/graphs --output_dir /workspace/outputs/model_search_10x5_docker --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p --normalization_key spanorm_to_range --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/uncertainty_heuristic.json --output_dirname uncertainty_heuristic_final --repeat 9 --splits 0,1,2,3,4 --stage2_readout none --ray_temp_dir /tmp/ms/f9g6_aa04ad6dbb --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/uncertainty_heuristic.json --no_validation",`
- `--graphs_dir`: `/workspace/data/CosMx/graphs`
- resolved graphs dir: `/home/shay/SORBET/data/CosMx/graphs`
- `--data_dir`: `not present`
- `--subgraph_masks`: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- `--no_validation`: `False`
- `--stochastic_anchors`: `False`

