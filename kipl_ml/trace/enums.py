from enum import StrEnum

from kipl_ml.data import assets


class Feats(StrEnum):
    DIRS = assets.DIRS
    SIZES = assets.SIZES
    TIMES = assets.TIMES  # Raw trace times in seconds (float)
    DECOY = assets.DECOY
    TIME_BINS = "time_bins"  # Observation times in bin indices (int)
    TIMES_NORMALIZED = f"normalized_{TIMES}"
    TIMES_MAX_NORMALIZED = f"max_normalized_{TIMES}"
    CUM_TIMES = f"cum_{TIMES}"
    CUM_SIZES = f"cum_{SIZES}"
    CUM_SIZES_NORMALIZED = f"normalized_{CUM_SIZES}"
    CUM_SIZES_MAX_NORMALIZED = f"max_normalized_{CUM_SIZES}"
    LABEL = "label"
    IATS = "iats"
    IATS_NORMALIZED = f"normalized_{IATS}"
    IATS_MAX_NORMALIZED = f"max_normalized_{IATS}"
    LOG1P_IATS = f"log1p_{IATS}"
    UP_IATS = f"up_{IATS}"
    UP_IATS_NORMALIZED = f"up_{IATS_NORMALIZED}"
    DOWN_IATS = f"down_{IATS}"
    DOWN_IATS_NORMALIZED = f"down_{IATS_NORMALIZED}"
    UP_PACKETS = "up_packets"
    DOWN_PACKETS = "down_packets"
    TIME_DIRS = f"{TIMES}_dirs"
    IAT_DIRS = f"{IATS}_dirs"
    IAT_DIRS_NORMALIZED = f"{IATS_NORMALIZED}_dirs"
    BURST_EDGES = "burst_edges"
    BURST_LENS = "burst_lens"
    BURST_DURS = "burst_durs"
    BURST_DIRS = "burst_dirs"
    BURST_RELDURS = "burst_reldurs"
    FLOW_IATS = "flow_iats"
    FLOW_IATS_NORMALIZED = f"normalized_{FLOW_IATS}"
    LOG_INV_FLOW_IATS = f"log_inv_{FLOW_IATS}"
    LOG_INV_FLOW_IATS_NORMALIZED = f"log_inv_{FLOW_IATS_NORMALIZED}"
    LOG_INV_FLOW_IATS_NORMALIZED_DIRS = f"log_inv_{FLOW_IATS_NORMALIZED}_dirs"
    LOG_INV_FLOW_IAT_DIRS = f"{LOG_INV_FLOW_IATS}_dirs"
    RUNNING_RATE_SIZES = f"running_rate_{SIZES}"
    RUNNING_RATE_SIZES_MAX_NORMALIZED = f"max_normalized_running_rate_{SIZES}"
    SIZE_DIRS = f"{SIZES}_dirs"
    CUM_SIZE_DIRS = f"cum_{SIZE_DIRS}"
    CUM_SIZE_DIRS_MAX_NORMALIZED = f"max_normalized_{CUM_SIZE_DIRS}"
    TAM_UP_COUNTS = "tam-upload"
    TAM_UP_DECOY = "tam-upload-decoy"
    TAM_UP_COUNTS_MAX_NORMALIZED = f"{TAM_UP_COUNTS}_max_normalized"
    TAM_DOWN_COUNTS = "tam-download"
    TAM_DOWN_DECOY = "tam-download-decoy"
    TAM_TIMES = "tam-times"
    TAM_BINS = "tam-bins"
    TAM_DOWN_COUNTS_MAX_NORMALIZED = f"{TAM_DOWN_COUNTS}_max_normalized"
    # Per-direction population timestamp std, divided by the TAM window width.
    TAM_UP_TIME_STD = "tam-upload-time-std"
    TAM_DOWN_TIME_STD = "tam-download-time-std"

    # Helpers:
    DIR_PROBS = "dir_probs"
    UP_BUFFER = "up_buffer"
    UP_COUNT = "up_count"
    BW_BUDGET = "bw_budget"  # Allowed extra packets / normal packet.
    BW_UTILIZATION = "bw_utilization"  # Decoys / (budget * max(normals, 1)) so far.
    CUM_NORMAL_COUNT = "cum_normal_count"
    CUM_DECOY_COUNT = "cum_decoy_count"
    UP_DECOY_COUNT = "up_decoy_count"
    DOWN_BUFFER = "down_buffer"
    DOWN_COUNT = "down_count"
    DOWN_DECOY_COUNT = "down_decoy_count"
    ACTION_LOGITS = "action_logits"
    STATE_VALUE = "state_value"
    SEQ_LENS = "seq_lens"
    TERMINATED = "terminated"
    TRUNCATED = "truncated"
    BOOTSTRAP_VALUE = "bootstrap_value"
    Dt_BINS = "dt_bins"  # Bin duration (int)
    Dt = "dt_s"  # Duration in seconds (float)
    WINDOW_BINS = "window-bins"
    SILENCE_FLAG = "silence_flag"
    DISC_ID = "disc_id"
    # Critic-only scores from completed decision windows.
    PREV_CLF = "prev_clf"
    MEAN_CLF = "mean_clf"
    LEAGUE_EXPOSURE = "league_exposure"
    # Pre-action selector state; -1 marks padded rollout entries.
    CURRENT_CLIENT_BRICK = "current_client_brick"
    CURRENT_SERVER_BRICK = "current_server_brick"

    def __str__(self) -> str:
        return self.value

    def __repr__(self) -> str:
        return self.value
