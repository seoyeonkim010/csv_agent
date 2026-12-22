import os
from pathlib import Path
from pprint import pprint

from dotenv import find_dotenv, load_dotenv

REPO_ROOT = Path(__file__).resolve().parent
CSV_DATA_DIR = REPO_ROOT / "csv_agent" / "data"

load_dotenv(find_dotenv(), override=False)
os.environ.setdefault("CSV_AGENT_DATA_DIR", str(CSV_DATA_DIR))

from csv_agent import intelligent_csv_query_langgraph


if __name__ == "__main__":
    question = "What is the test program with the highest yield?"
    result = intelligent_csv_query_langgraph(question)
    pprint(result)
