"""Central configuration and domain constants for Flipkart CSAT prediction."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "Customer_support_data.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE = 0.20
CV_FOLDS = 5

TARGET_COL = "CSAT Score"
ID_COLS = ["Unique id", "Order_id"]

REQUIRED_COLUMNS = [
    "Unique id",
    "channel_name",
    "category",
    "Sub-category",
    "Customer Remarks",
    "Order_id",
    "order_date_time",
    "Issue_reported at",
    "issue_responded",
    "Survey_response_Date",
    "Customer_City",
    "Product_category",
    "Item_price",
    "connected_handling_time",
    "Agent_name",
    "Supervisor",
    "Manager",
    "Tenure Bucket",
    "Agent Shift",
    "CSAT Score",
]

TENURE_ORDER = [
    "On Job Training",
    "0-30",
    "31-60",
    "61-90",
    ">90",
]

LOW_CARDINALITY_NOMINALS = [
    "channel_name",
    "category",
    "Product_category",
    "Agent Shift",
    "Manager",
]

HIGH_CARDINALITY_NOMINALS = [
    "Sub-category",
    "Supervisor",
    "Agent_name",
    "Customer_City",
]

CSAT_CLASSES = [1, 2, 3, 4, 5]
CSAT_ZERO_BASED = [0, 1, 2, 3, 4]

GITHUB_REPO_URL = "https://github.com/subornoroychowdhury7-afk/project-2"
