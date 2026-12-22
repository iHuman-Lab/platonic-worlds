from pathlib import Path
from types import SimpleNamespace

from dataset.torch_dataset import get_car_racing_dataloaders, make_inner_split, make_recovery_split
from dataset.trials import cut_recovery_data, format_counts
from env.collect import collect_dataset, recovery_run_args
from evaluate.action_control import extract_rollout_inputs, run_action_control
from evaluate.compare import compare_scores
from evaluate.finetune_actions import action_intervals, extract_action_scores
from evaluate.finetune_comparison import compare_conditions, evaluate_comparison
from evaluate.temporal_analysis import (
    boundary_analysis,
    extract_margin_traces,
    shift_analysis,
    timing_analysis,
    transfer_analysis,
    verdict_analysis,
)
from evaluate.temporal_generalization import label_summary, requirement_tables, requirement_timing, transfer_intervals
from evaluate.readout_matrix import check_readout_inputs, fit_readout_matrix, summarize_readout_matrix
from env.preview_episode import load_episode, play_episode
from trainers.conv_jepa import train_conv_jepa, train_world_model
from trainers.dynamics_trainer import format_results, run_dynamics_experiment, train_final_dynamics
from trainers.encoder_trainer import run_encoder_training
from trainers.invariance_eval import run_invariance_experiment
from trainers.joint_trainer import run_joint_experiment
from trainers.predictor_finetune import (
    gradient_contributions,
    measure_gradient_scales,
    record_weight_choice,
    run_selection_stage,
    train_comparison,
)
from trainers.readout import train_readout
from trainers.temporal_gradient import check_temporal_gradient
from trainers.transfer_eval import format_adaptation, format_transfer, run_adaptation_experiment, run_transfer_experiment
from utils import load_config, skip_run

# The configuration: every YAML file in configs/ merged into one dict
config = load_config("configs")


# --- Recovery study: data (Tasks 2-3). Tasks 1 and 7 add library code and tests only, no blocks ----


with skip_run("skip", "collect_recovery_data") as check, check():
    # Three runs for the recovery study; settings in `collect_recovery`
    for run in config["collect_recovery"]["runs"]:
        collect_dataset(recovery_run_args(config, run))


with skip_run("skip", "preview_env_episode") as check, check():
    # Replay a saved episode; needs images mode and a desktop display
    preview_path = Path(config["preview"]["episode"])
    episode = load_episode(preview_path)
    play_episode(episode, preview_path, int(config["preview"]["fps"]))


with skip_run("skip", "make_recovery_split") as check, check():
    # Run once: writes recovery_data.split_file and refuses to replace it
    make_recovery_split(config)


with skip_run("skip", "cut_recovery_data") as check, check():
    # Task 3 on the saved split: trials and outcomes per run, saved to results/stl_recovery
    summary = cut_recovery_data(config)
    print(format_counts(summary, config["recovery_data"]["min_timing_share"]))


# --- Task 4: world model from images and actions --------------------------------------------------


with skip_run("skip", "train_world_model") as check, check():
    # Task 4: images and actions only, on the saved recovery split; val metrics go to world_model.results_file
    train_world_model(config)


# --- Task 5: readout from frozen embeddings -------------------------------------------------------


with skip_run("skip", "fit_readout") as check, check():
    # Task 5: e_y from the frozen task 4 teacher's embedding of real frames; errors go to readout.results_file
    train_readout(config)


# --- Task 6: scores from true positions, real and imagined futures --------------------------------


with skip_run("skip", "compare_scores") as check, check():
    # Task 6 on compare.split: scores A, B and C per trial and the summary go to the compare files
    compare_scores(config)


# --- Task 8: readout matrix on recorded and imagined embeddings -----------------------------------


with skip_run("skip", "check_readout_inputs") as check, check():
    # Task 8, train and val only: trials, frozen embeddings and task 6 reproduced; saved to readout_matrix.results_file
    check_readout_inputs(config)


with skip_run("skip", "fit_readout_matrix") as check, check():
    # Task 8: heads fitted on train recorded or imagined embeddings, scored on val; saved to the readout_matrix files
    fit_readout_matrix(config)


with skip_run("skip", "summarize_readout_matrix") as check, check():
    # Task 8 summary over seeds from the saved matrix, no refitting; saved to readout_matrix.results_file
    summarize_readout_matrix(config)


# --- Task 9A: action control and temporal-loss gradient check -------------------------------------


with skip_run("skip", "extract_rollout_inputs") as check, check():
    # Task 9A: start latents and actions of every train and val trial, checked against the task 8 cache
    extract_rollout_inputs(config)


with skip_run("skip", "run_action_control") as check, check():
    # Task 9A: original vs within-mode swapped actions vs repeated start; saved to action_control.results_file
    run_action_control(config)


with skip_run("skip", "check_temporal_gradient") as check, check():
    # Task 9A: temporal loss alone, backward through the frozen heads, no optimizer step; saved to action_control.results_file
    check_temporal_gradient(config)


# --- Task 9B: predictor fine-tuning with margin and robustness losses -----------------------------


with skip_run("skip", "make_inner_split") as check, check():
    # Task 9B, run once: task 3 train tracks into inner_fit and inner_holdout per run; refuses to replace the file
    make_inner_split(config)


with skip_run("skip", "measure_gradient_scales") as check, check():
    # Task 9B: each loss term's gradient norm at the task 4 weights, inner_fit only; saved to predictor_finetune.results_file
    measure_gradient_scales(config)


with skip_run("skip", "select_finetune_lr") as check, check():
    # Task 9B: JEPA-only runs at every lr_grid rate on inner_fit, scored on inner_holdout; saved under selection_lr
    run_selection_stage(config, "lr")


with skip_run("skip", "select_finetune_weights") as check, check():
    # Task 9B: each auxiliary weight alone at predictor_finetune.lr on inner_fit, scored on inner_holdout; the choice is saved
    run_selection_stage(config, "weights")
    record_weight_choice(config)


with skip_run("skip", "train_comparison") as check, check():
    # Task 9B: jepa, margin, robustness and both on all train trials, five seeds each; final weights to predictor_finetune.comparison_dir
    train_comparison(config)


with skip_run("skip", "comparison_gradients") as check, check():
    # Task 9B: each weighted objective's share of the update at the task 4 and final weights, fixed train batches
    gradient_contributions(config)


with skip_run("skip", "evaluate_comparison") as check, check():
    # Task 9B: task 4 and every comparison run on val, through task 8's heads and a fresh head per predictor
    evaluate_comparison(config)


with skip_run("skip", "compare_conditions") as check, check():
    # Task 9B: paired track-resampled differences between the conditions on val, per reader group
    compare_conditions(config)


with skip_run("skip", "extract_action_scores") as check, check():
    # Task 9B: task 9A's within-mode action swaps and repeated start on task 4 and every fine-tuned predictor, val
    extract_action_scores(config)


with skip_run("skip", "action_intervals") as check, check():
    # Task 9B: track intervals of the swap and repeated-start effects per condition, and differences in swap effect
    action_intervals(config)


# --- Task 9C: what temporal supervision changed, from the saved 9B predictors ---------------------


with skip_run("skip", "extract_margin_traces") as check, check():
    # Task 9C: per-step margins of every task 9B predictor on val and train rollouts and recorded val latents
    extract_margin_traces(config)


with skip_run("skip", "verdict_analysis") as check, check():
    # Task 9C: errors on settled and failed trials, false successes and missed recoveries, with paired track intervals
    verdict_analysis(config)


with skip_run("skip", "boundary_analysis") as check, check():
    # Task 9C: error, bias and verdict agreement in fixed bins of |true robustness| near the satisfaction boundary
    boundary_analysis(config)


with skip_run("skip", "shift_analysis") as check, check():
    # Task 9C: errors, verdicts and AUROC before and after removing each predictor's train-fitted constant shift
    shift_analysis(config)


with skip_run("skip", "timing_analysis") as check, check():
    # Task 9C: deciding-step match and distance, margin-shape error and error by horizon step, all unchanged by a shift
    timing_analysis(config)


with skip_run("skip", "transfer_analysis") as check, check():
    # Task 9C: every metric on rollouts and on recorded val latents, the imagined-minus-recorded gap and its differences
    transfer_analysis(config)


# --- Task 10A: the 9B predictors under other deadlines and holds ----------------------------------


with skip_run("skip", "requirement_labels") as check, check():
    # Task 10A: true labels under every evaluated deadline and hold, how far each is from training, the modal-step reference
    label_summary(config)


with skip_run("skip", "requirement_tables") as check, check():
    # Task 10A: every metric under each evaluated deadline and hold, zero-shot and with a train-fitted shift removed
    requirement_tables(config)


with skip_run("skip", "transfer_intervals") as check, check():
    # Task 10A: advantage over margin at the training pair, its mean over unseen pairs, and their interaction
    transfer_intervals(config)


with skip_run("skip", "requirement_timing") as check, check():
    # Task 10A: deciding-step match and distance under each evaluated deadline and hold, with paired differences
    requirement_timing(config)


# --- Earlier experiments, on main before this study -----------------------------------------------


with skip_run("skip", "collect_env_data") as check, check():
    # Options live in the `collect` block of configs/config.yaml
    collect_dataset(SimpleNamespace(**config["collect"]))


with skip_run("skip", "car_racing_dataloaders") as check, check():
    data_loaders = get_car_racing_dataloaders(config)
    batch = next(iter(data_loaders["train"]))


with skip_run("skip", "train_conv_jepa") as check, check():
    data_loaders = get_car_racing_dataloaders(config)
    train_conv_jepa(config, data_loaders)


with skip_run("skip", "constraint_dynamics") as check, check():
    results = run_dynamics_experiment(config)
    print(format_results(results))


with skip_run("skip", "train_transfer_variants") as check, check():
    for variant, variant_cfg in config["transfer"]["variants"].items():
        if not variant_cfg["active"]:
            continue
        if variant_cfg["train_dynamics"]:
            train_final_dynamics(config, variant)
        run_encoder_training(config, variant)


with skip_run("skip", "frozen_dynamics_transfer") as check, check():
    results = run_transfer_experiment(config)
    print(format_transfer(results))


with skip_run("skip", "domain_adaptation") as check, check():
    results = run_adaptation_experiment(config)
    print(format_adaptation(results))


with skip_run("skip", "common_space") as check, check():
    run_joint_experiment(config)


with skip_run("skip", "invariance_tests") as check, check():
    run_invariance_experiment(config)
