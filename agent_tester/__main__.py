import sys
from pathlib import Path

# Make the project root (config.py / agent.py used by the LLM judge) importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_tester.cli import main  # noqa: E402

sys.exit(main())
