"""
MS4.2 subprocess worker.

Runs a single (morphology, protocol) simulation in an isolated process,
extracts scalar result data, and pickles a ResultRecord to disk.

Usage (called by ms4_2_cycling_degradation.py — do not invoke directly):
    python ms4_2/worker.py <morph_name> <proto_name> <n_cycles> <pickle_path>

Exit codes:
    0  — ResultRecord successfully pickled (simulation may be partial)
    1  — Fatal error; no pickle written
"""
import io
import pickle
import sys
from pathlib import Path

# Ensure nmc811/ is on sys.path so ms4_2 package imports work regardless of
# where the subprocess is launched from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Force UTF-8 output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def main() -> None:
    if len(sys.argv) != 5:
        print(f"Usage: worker.py <morph_name> <proto_name> <n_cycles> <pickle_path>",
              file=sys.stderr)
        sys.exit(1)

    morph_name  = sys.argv[1]
    proto_name  = sys.argv[2]
    n_cycles    = int(sys.argv[3])
    pickle_path = Path(sys.argv[4])

    # Imports deferred to here so they only happen inside the subprocess.
    from ms4_2.morphologies import MORPHOLOGY_BY_NAME
    from ms4_2.protocols import PROTOCOLS
    from ms4_2.runner import run_case
    from ms4_2.analysis import extract_record
    from ms4_2.result_record import ResultRecord

    # Look up morphology
    if morph_name not in MORPHOLOGY_BY_NAME:
        print(f"[worker] Unknown morphology: {morph_name!r}", file=sys.stderr)
        sys.exit(1)
    morph = MORPHOLOGY_BY_NAME[morph_name]

    # Look up protocol
    proto_by_name = {p.name: p for p in PROTOCOLS}
    if proto_name not in proto_by_name:
        print(f"[worker] Unknown protocol: {proto_name!r}", file=sys.stderr)
        sys.exit(1)
    proto = proto_by_name[proto_name]

    # Run simulation and extract data
    try:
        sol = run_case(morph, proto, n_cycles=n_cycles)
        record = extract_record(sol, morph_name, proto_name, n_cycles)
    except Exception as exc:
        print(f"[worker] Simulation failed for {morph_name} | {proto_name}: {exc}",
              file=sys.stderr)
        record = ResultRecord.failed(morph_name, proto_name)

    # Pickle result
    with open(pickle_path, "wb") as fh:
        pickle.dump(record, fh)

    print(f"[worker] Record written: {pickle_path}")


if __name__ == "__main__":
    main()
