#!/bin/bash
# All analyses from the learning curves. The sources in external/ are listed in the README.
set -e
cd "$(dirname "$0")"
export OPENBLAS_CORETYPE=Haswell
mkdir -p ../data ../results/analyses

# learning curves and comparison methods
python lcdb11_data.py
python lcdb10_data.py
python parametric_laws.py
python parametric_laws_lm.py 1 four
python reference_curve_methods.py
python context_curve_networks.py ctx 1500
python context_curve_networks.py real 1500
python pretrained_curve_networks.py lc_pfn
python pretrained_curve_networks.py chronos2

# light version
for v in complete without_siblings trees_only ridge_only; do python forecast_light_version.py $v; done
for a in reference_groups reference_groups_pooled_scores without_reference_curves number_of_siblings components_10_groups performance_measures random_splits; do
  python light_version_analyses.py $a
done

# family chart and single-curve model
python forecast_family_chart.py family_chart 0 1
python forecast_family_chart.py single_curve 0 1
python forecast_family_chart.py without_siblings 0 1 three
python forecast_family_chart.py pooled_scores 0 1 three
for v in family_chart single_curve; do
  python family_chart_analyses.py reference_groups $v 10,20,40,80 0
  python family_chart_analyses.py reference_groups $v 10,20,40,80 1,2
  for m in accuracy f1 auc logloss; do python family_chart_analyses.py performance_measures $v $m; done
done
for v in without_siblings pooled_scores; do python family_chart_analyses.py components $v 1; done
for v in single_error single_error_siblings single_error_fast_siblings smoothed_level smoothed_level_siblings whole_curve_siblings without_tabnet development_family_chart development_single_curve; do
  python forecast_by_input.py $v 0 1
done

# image and text sets
python images_texts_features.py
python images_texts_curves.py 0 1
python images_texts_forecasts.py
python images_texts_curve_networks.py
python family_chart_analyses.py images_texts
python family_chart_analyses.py corrupted_data
python within_labels_curves.py 0 1
python within_labels_forecasts.py

# statistics
for f in interval_calibration main_statistics shared_sources input_comparison model_choice; do python $f.py; done
