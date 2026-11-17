"""DME: Diabetes Multi-modal Engine.

Model A  - glucose forecaster (LSTM seq2seq, 1-4 h quantiles) + HbA1c trajectory (XGBoost)
Model B  - dietary NLP extractor (HuggingFace BERT token classifier + nutrient table)
Model C  - metabolic profiler (XGBoost: insulin-resistance index + risk category)
Model D  - lifestyle decision engine (PPO agent behind a deterministic safety shield)
Module E - summary generator (fact sheet -> template or LLM -> numeric verifier)
"""
