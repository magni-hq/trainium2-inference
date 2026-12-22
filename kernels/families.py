"""One family rule for make_bundle.py and analyze_bench.py."""
import re

FAMILY_SUFFIXES = ("_stock", "_full", "_tune", "_probe")   # module-name suffixes, each optionally followed by digits


def family(kernel):
    """Strip known module-name suffixes (each optionally numbered) repeatedly, plus a bare generation number on the
    last component only when it follows one of the known family stems: rmsnorm_res2 -> rmsnorm_res,
    moe_tkg_stock2 -> moe_tkg, mlp_tkg_tune2 -> mlp_tkg, mlp_cte_probe2 -> mlp_cte; a real trailing digit such as
    attn_fp8 is kept."""
    k = kernel
    while True:
        m = re.search(r"(%s)\d*$" % "|".join(FAMILY_SUFFIXES), k)
        if not m:
            break
        k = k[:m.start()]
    m = re.match(r"^(rmsnorm_res|decode_attn|mlp_tkg|kv_write|moe_tkg)\d+$", k)
    return m.group(1) if m else k
