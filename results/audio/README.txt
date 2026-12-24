audio_predictions.csv: one row per 4-way test window (decision, species, confidences, cluster, truth).
audio_detector_outputs.csv: same answers in the Ghost detector_outputs.csv columns, plus audio_ columns.
  survey_id is empty because the audio data has no surveys, sites or waves; species_id are BirdCLEF codes.
  It shows the format can plug into the Ghost platform; it is not an input the Ghost model can use as is.
Everything else: copied unchanged from /kaggle/working and /kaggle/working/addons.
