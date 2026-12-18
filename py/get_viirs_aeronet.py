"""Download VIIRS Deep Blue monthly L3 (AERDB_M3, SNPP and NOAA-20, 1 deg) and all AERONET sites (daily AOD).

VIIRS needs an Earthdata login (~/.netrc); AERONET is open. Network only.
Out: Data/VIIRS/*.nc ; Data/AERONET/all/aeronet_{L15,L20}_YYYYMM.csv
"""
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MONTHS = [(2024, m) for m in range(6, 13)] + [(2025, m) for m in range(1, 13)]


def viirs():
    # for s in ("AERDB_M3_VIIRS_SNPP", "AERDB_M3_VIIRS_NOAA20"):  # [2026-12-17, old]
    for s in ("AERDB_M3_VIIRS_SNPP", "AERDB_M3_VIIRS_NOAA20", "AERDB_M3_VIIRS_NOAA21"):
        for v in ("2.1", "2"):
            u = (f"https://cmr.earthdata.nasa.gov/search/granules.json?short_name={s}&version={v}"
                 "&temporal=2024-08-01T00:00:00Z,2025-08-31T00:00:00Z&page_size=100")
            g = json.load(urllib.request.urlopen(u, timeout=60))["feed"]["entry"]
            if g:
                break
        print(s, v, len(g))
        for e in g:
            link = next(l["href"] for l in e["links"] if l["href"].startswith("https") and l["href"].endswith(".nc"))
            f = ROOT / "Data/VIIRS" / link.split("/")[-1]
            if f.exists() and f.stat().st_size > 1e5:
                continue
            r = subprocess.run(["curl", "-s", "-f", "-n", "-L", "-c", "/dev/null", "-b", "/dev/null", "-o", str(f), link])
            ok = f.exists() and f.read_bytes()[:4] in (b"\x89HDF", b"CDF\x01")
            print(f.name, r.returncode, ok, f.stat().st_size if f.exists() else 0)
            if not ok:
                f.unlink(missing_ok=True)
                print("failed:", link)
                return


def aeronet():
    for y, m in [(2010, k) for k in range(1, 13)] + MONTHS:
        for lev in ("20", "15"):
            f = ROOT / f"Data/AERONET/all/aeronet_L{lev}_{y}{m:02d}.csv"
            if (f.exists() and f.stat().st_size > 1000) or (y == 2010 and lev == "15"):
                continue
            d = 31 if m in (1, 3, 5, 7, 8, 10, 12) else 30 if m != 2 else 28
            u = (f"https://aeronet.gsfc.nasa.gov/cgi-bin/print_web_data_v3?year={y}&month={m}&day=1&year2={y}&month2={m}"
                 f"&day2={d}&AOD{lev}=1&AVG=20&if_no_html=1")
            b = urllib.request.urlopen(u, timeout=600).read()
            f.write_bytes(b)
            print(f.name, len(b), flush=True)


if __name__ == "__main__":
    {"viirs": viirs, "aeronet": aeronet}[sys.argv[1]]()
