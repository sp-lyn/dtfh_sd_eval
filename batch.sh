# fully specified, single command
python cli.py run \
  ./sample_data/simplified_original_dtfh_data.csv \
  ./sample_data/synthetic_dtfh_data.csv \
  --n-samples 295 \
  --n-features 20 \
  --sensitive-col encounters_encounterClass \
  --sensitive-col patient_demographics_age \
  --qid-col vital_signs_heartRate_value_p1d \
  --qid-col lab_results_hdl_value_p1d \
  --ad-sensitive-col lab_results_albuminUS_value_p1d \
  --output report.pdf
