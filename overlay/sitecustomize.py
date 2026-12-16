# trn_nki_overlay hook . Python imports sitecustomize from sys.path (PYTHONPATH included)
# at startup in every process, including vLLM workers. Chains to the next sitecustomize on sys.path, if any.
import os, sys
if os.environ.get("TRN_NKI_OVERLAY") == "1":
    try:
        import trn_nki_overlay
        trn_nki_overlay.install()
    except Exception as e:  # never break interpreter startup
        print(f"[trn_nki_overlay] install failed: {e!r}", file=sys.stderr)
_here = os.path.dirname(os.path.abspath(__file__))
for _p in sys.path:
    if _p and os.path.abspath(_p) != _here and os.path.exists(os.path.join(_p, "sitecustomize.py")):
        import importlib.util as _u
        _s = _u.spec_from_file_location("_chained_sitecustomize", os.path.join(_p, "sitecustomize.py"))
        _s.loader.exec_module(_u.module_from_spec(_s))
        break
