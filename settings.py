"""All settings for the MAIN STUDY. Change them here, and nowhere else.

Important: the cases are built once (step 1) and saved in results/. If you change the
case settings after that, delete the folder "results" first, so new cases are built.
"""

# ---- Data and cases -----------------------------------------------------------------
DATASETS = ["olist", "bank"]                  # both datasets are run in one go

# 170 FRESH cases per dataset (no seller or client from the pilot is used again)
CASES_PER_TYPE = {"real": 40, "clear_winner": 20, "trade_off": 50, "near_tie": 60}
N_VALIDATION_CASES = 10                       # extra clear-winner cases, only for the model check
MAX_CASES_PER_ROW = 2                         # a seller / client may appear in at most 2 cases
PILOT_CASE_FILES = ["pilot_cases/olist_cases.json", "pilot_cases/bank_cases.json"]   # their rows are left out

# ---- The ML model behind the "chance" on every card ---------------------------------
# Step 1 compares three models with the same inputs and the same 5-fold cross-validation:
#   logistic regression (as in the pilot), random forest (BAGGING), gradient boosting (BOOSTING).
# "auto" keeps the model with the lowest Brier score (it rewards a good ranking AND correct percentages,
# which matters because the card shows the percentage and expected value = chance x value).
EVIDENCE_MODEL = "auto"                       # or "logistic_regression", "random_forest", "gradient_boosting"

# ---- How often the AI is asked ------------------------------------------------------
N_RUNS = 3          # every version of a case is asked 3 times (odd, so there is always a most common answer)
N_VOTES = 3         # C2 = the majority of 3 answers of the main model

# ---- The three AI models (one per "slot") ---------------------------------------------
# If a model cannot be downloaded (licence not accepted yet, no token) or fails the model check,
# step 2 uses its free backup instead, so the run never waits for you. The report says which was used.
MODELS = {
    "M1": {"name": "Qwen/Qwen2.5-7B-Instruct", "short": "Qwen", "backup": "", "backup_short": ""},
    "M2": {"name": "meta-llama/Llama-3.1-8B-Instruct", "short": "Llama",
           "backup": "ibm-granite/granite-3.1-8b-instruct", "backup_short": "Granite"},
    "M3": {"name": "mistralai/Mistral-7B-Instruct-v0.3", "short": "Mistral",
           "backup": "allenai/OLMo-2-1124-7B-Instruct", "backup_short": "OLMo"},
}
MAIN_SLOT = "M1"                              # C1, C2 and the 3-agent team C3 use this model (as in the pilot)
FOUR_BIT = False                              # the AI-LAB L4 GPU (24 GB) holds a full 7-8B model
TEMPERATURE = 0.7                             # some randomness, as in normal use
MAX_NEW_TOKENS = 200                          # maximum length of one answer
MAX_ANSWERS_PER_BATCH = 32                    # answers the GPU writes at the same time
ALLOW_CPU = False                             # without a GPU the run is far too slow

# ---- Validation ---------------------------------------------------------------------
PASS_THRESHOLD = 0.9                          # model check: at least 90% correct on every test
N_BOOTSTRAP = 1000                            # resamples for the 95% confidence intervals
N_SHUFFLES = 200                              # reshuffles for the chance level of flip rates

# ---- Folders and randomness ---------------------------------------------------------
DATA_FOLDER = "data"                          # put the csv files here yourself if a download fails
RESULTS_FOLDER = "results"                    # everything the main study produces goes here
RANDOM_SEED = 2027                            # cases and ML folds (the main study does not repeat the pilot's draws)
GENERATION_SEED = 2028                        # the AI answers. Run 1 used 2027; run 2 (from scratch, after the bug
                                              # fixes) uses 2028, so every AI answer is new while the cases stay the same
