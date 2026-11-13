"""Membuktikan lapisan API menghasilkan angka dan bentuk JSON yang sama dengan CLI.

Skrip ini bukan unit test pytest: repo ini tidak memakai pytest, dan seluruh
verifikasi lain (``verify_pipeline_parity.py``, ``verify_recommendation_parity.py``,
``verify_determinism.py``) berbentuk skrip dengan kode keluar. Gaya itu dipertahankan
agar kelima verifikasi dapat dijalankan dengan cara yang sama.

Yang diperiksa:

1. **Kontrak** — lima blok puncak dan 22 kunci per entri, sama dengan
   ``outputs/metrics/recommendation_example.json`` (golden file).
2. **API = golden file** — untuk kelima mahasiswa, entri hasil ``POST /recommend``
   identik dengan entri pada golden file, bukan sekadar berkode 200.
3. **API = CLI** — ``POST /recommend`` dibandingkan dengan ``scripts/recommend.py``
   yang dijalankan sebagai subprocess, pada tanggal dasar tertentu dan pada
   metode baseline.
4. **Jalur payload klien** — riwayat yang dikirim lewat ``transactions``
   menghasilkan angka yang sama dengan membaca ``expenses.csv``.
5. **Penolakan masukan lewat HTTP** — nominal negatif, kategori tak dikenal,
   metode tak dikenal, dan bidang tak dikenal harus ditolak dengan 422.
6. **Riwayat belum cukup** — harus 200 dengan ``status: INSUFFICIENT_HISTORY``
   dan ``predicted_total_expense_7d`` bernilai ``null``, bukan 4xx/5xx.
7. **Batas D3** — setiap entri membawa ``model_status`` dan ``usage_warning``,
   dan tidak ada saran tindakan.

Cara pakai (dari akar repo)::

    python api/test_api.py

Keluar dengan kode 0 bila seluruh pemeriksaan lulus, 1 bila ada yang gagal.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

# Peringatan deprecation starlette saat memakai httpx muncul di waktu impor dan
# bukan bagian dari yang diuji; diredam agar keluaran verifikasi tetap terbaca.
warnings.filterwarnings("ignore", message=".*starlette.testclient.*")
warnings.filterwarnings("ignore", message=".*install `httpx2` instead.*")

import pandas as pd
from fastapi.testclient import TestClient

# Skrip ini dijalankan sebagai berkas (``python api/test_api.py``), sehingga akar
# repo belum ada pada sys.path. Pola yang sama dipakai scripts/*.py.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.main import CLIENT_PAYLOAD_LABEL, app, quiet_unknown_categories  # noqa: E402
from finmind_ml import forecasting, preprocessing, recommendation  # noqa: E402

GOLDEN_PATH = PROJECT_ROOT / "outputs" / "metrics" / "recommendation_example.json"
CLI_PATH = PROJECT_ROOT / "scripts" / "recommend.py"
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "expenses.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "expense_forecaster.joblib"

#: Blok puncak dokumen rekomendasi, sesuai golden file.
EXPECTED_TOP_LEVEL_BLOCKS = (
    "schema_version",
    "model",
    "input",
    "rules",
    "recommendations",
)

#: Jumlah kunci pada satu entri rekomendasi.
EXPECTED_ENTRY_KEYS = 22

#: Kata yang menandakan saran tindakan; dilarang oleh keputusan D3.
FORBIDDEN_ACTION_WORDS = (
    "kurangi",
    "hemat",
    "batasi",
    "turunkan",
    "tingkatkan",
    "alokasikan",
    "pangkas",
    "disarankan",
    "seharusnya",
    "jangan",
)

#: Tanggal dasar dengan riwayat cukup, dipakai untuk membandingkan API dengan CLI.
PARITY_AS_OF = "2024-12-10"


def canonical(payload: dict) -> str:
    """Bentuk kanonik untuk membandingkan dua dokumen JSON tanpa peduli urutan."""
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def run_cli(output_path: Path, *extra: str) -> subprocess.CompletedProcess:
    """Menjalankan ``scripts/recommend.py`` sebagai subprocess."""
    return subprocess.run(
        [sys.executable, str(CLI_PATH), "--output", str(output_path), *extra],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


# =============================================================================
# Pemeriksaan
# =============================================================================
def contract_checks(golden: dict) -> list[tuple[str, bool, str]]:
    """Memastikan golden file masih berbentuk kontrak yang dijanjikan."""
    blocks = tuple(golden)
    entries = golden.get("recommendations", [])
    widths = sorted({len(entry) for entry in entries})
    return [
        (
            "Golden file memuat lima blok puncak",
            blocks == EXPECTED_TOP_LEVEL_BLOCKS,
            ", ".join(blocks),
        ),
        (
            "Setiap entri golden memuat 22 kunci",
            widths == [EXPECTED_ENTRY_KEYS],
            f"lebar {widths} pada {len(entries)} entri",
        ),
        (
            "schema_version golden = RECOMMENDATION_VERSION",
            golden.get("schema_version") == recommendation.RECOMMENDATION_VERSION,
            str(golden.get("schema_version")),
        ),
    ]


def recommendation_parity_checks(
    client: TestClient, golden: dict
) -> list[tuple[str, bool, str]]:
    """Membandingkan ``POST /recommend`` dengan golden file, entri per entri."""
    differences: list[str] = []
    for expected in golden["recommendations"]:
        student = expected["student"]
        response = client.post("/recommend", json={"student": student})
        if response.status_code != 200:
            differences.append(f"{student}: kode {response.status_code}")
            continue
        received = response.json()["recommendations"][0]
        if canonical(received) != canonical(expected):
            keys = [key for key in expected if received.get(key) != expected[key]]
            differences.append(f"{student}: {', '.join(keys)}")

    checks = [
        (
            "API /recommend = golden file per mahasiswa",
            not differences,
            f"{len(golden['recommendations'])} entri identik"
            if not differences
            else "beda pada " + "; ".join(differences),
        )
    ]

    sample = client.post(
        "/recommend", json={"student": golden["recommendations"][0]["student"]}
    ).json()
    checks.append(
        (
            "Blok model API = golden file",
            canonical(sample["model"]) == canonical(golden["model"]),
            f"{len(sample['model'])} kunci sama",
        )
    )
    checks.append(
        (
            "Blok rules API = describe_rules()",
            sample["rules"] == recommendation.describe_rules(),
            f"versi {sample['rules'].get('version')}",
        )
    )
    checks.append(
        (
            "Blok input API menandai sumber CSV",
            sample["input"]["transactions"] == RAW_PATH.name
            and sample["input"]["as_of"] == recommendation.DEFAULT_AS_OF_LABEL,
            f"{sample['input']['transactions']} / {sample['input']['as_of']}",
        )
    )
    return checks


def cli_parity_checks(
    client: TestClient, directory: Path
) -> list[tuple[str, bool, str]]:
    """Membandingkan ``POST /recommend`` dengan CLI pada dua skenario berbeda."""
    cases = (
        (
            "tanggal dasar tertentu",
            {"student": "Priya", "as_of": PARITY_AS_OF},
            ("--student", "Priya", "--as-of", PARITY_AS_OF),
        ),
        (
            "metode baseline",
            {"student": "Aarav", "method": "baseline_global_mean"},
            ("--student", "Aarav", "--method", "baseline_global_mean"),
        ),
    )

    checks: list[tuple[str, bool, str]] = []
    for index, (label, body, cli_args) in enumerate(cases):
        output = directory / f"cli_{index}.json"
        completed = run_cli(output, *cli_args)
        if completed.returncode != 0 or not output.is_file():
            checks.append(
                (
                    f"CLI {label} berhasil dijalankan",
                    False,
                    f"kode {completed.returncode}: {completed.stderr.strip()[:120]}",
                )
            )
            continue

        from_cli = json.loads(output.read_text(encoding="utf-8"))
        response = client.post("/recommend", json=body)
        from_api = response.json()
        identical = (
            response.status_code == 200 and canonical(from_api) == canonical(from_cli)
        )
        checks.append(
            (
                f"API = CLI ({label})",
                identical,
                "dokumen identik" if identical else f"kode {response.status_code}",
            )
        )
    return checks


def prediction_checks(
    client: TestClient, artifact: dict, golden: dict
) -> list[tuple[str, bool, str]]:
    """Membandingkan ``POST /predict`` dengan modul dan dengan entri rekomendasi."""
    expected = golden["recommendations"][0]
    student = expected["student"]
    response = client.post("/predict", json={"student": student})
    if response.status_code != 200:
        return [("POST /predict berhasil", False, f"kode {response.status_code}")]

    payload = response.json()
    received = payload["predictions"][0]

    transactions = preprocessing.load_transactions(RAW_PATH)
    window = preprocessing.build_inference_features(transactions, student)
    with quiet_unknown_categories():
        direct = forecasting.predict(window.features, artifact)

    return [
        ("POST /predict berhasil", True, f"kode {response.status_code}"),
        (
            "Nilai /predict = forecasting.predict modul",
            abs(received["predicted_total_expense_7d"] - round(direct.prediction, 2))
            <= 0.005,
            f"{received['predicted_total_expense_7d']} nominal",
        ),
        (
            "Nilai /predict = nilai /recommend",
            received["predicted_total_expense_7d"]
            == expected["predicted_total_expense_7d"],
            f"{received['predicted_total_expense_7d']} vs "
            f"{expected['predicted_total_expense_7d']}",
        ),
        (
            "Jendela /predict = golden file",
            (received["as_of"], received["window_start"], received["window_end"])
            == (expected["as_of"], expected["window_start"], expected["window_end"]),
            f"{received['window_start']} s.d. {received['window_end']}",
        ),
        (
            "Batas toleransi /predict = golden file",
            (received["lower_bound"], received["upper_bound"], received["tolerance"])
            == (
                expected["lower_bound"],
                expected["upper_bound"],
                expected["tolerance"],
            ),
            f"{received['lower_bound']} - {received['upper_bound']}",
        ),
        (
            "Status dan peringatan ikut pada /predict",
            received["model_status"] == str(artifact["status"])
            and received["usage_warning"] == str(artifact["usage_warning"]),
            received["model_status"],
        ),
        (
            "Blok model /predict = golden file",
            canonical(payload["model"]) == canonical(golden["model"]),
            f"{len(payload['model'])} kunci sama",
        ),
    ]


def client_payload_checks(
    client: TestClient, golden: dict
) -> list[tuple[str, bool, str]]:
    """Membuktikan jalur ``transactions`` menghasilkan angka yang sama dengan CSV."""
    transactions = pd.read_csv(RAW_PATH)
    subset = transactions[transactions["student"] == "Priya"]
    rows = [
        {
            "date": str(row.date),
            "student": str(row.student),
            "category": str(row.category),
            "amount": float(row.amount),
        }
        for row in subset.itertuples(index=False)
    ]
    expected = next(
        entry for entry in golden["recommendations"] if entry["student"] == "Priya"
    )

    response = client.post(
        "/recommend", json={"student": "Priya", "transactions": rows}
    )
    if response.status_code != 200:
        return [
            (
                "Payload klien diterima",
                False,
                f"kode {response.status_code}: {response.text[:120]}",
            )
        ]

    payload = response.json()
    received = payload["recommendations"][0]
    return [
        (
            "Payload klien diterima",
            True,
            f"{len(rows)} transaksi Priya",
        ),
        (
            "Payload klien = CSV (angka sama)",
            canonical(received) == canonical(expected),
            f"{received['predicted_total_expense_7d']} nominal",
        ),
        (
            "input.transactions menandai payload klien",
            payload["input"]["transactions"] == CLIENT_PAYLOAD_LABEL,
            payload["input"]["transactions"],
        ),
    ]


def rejection_checks(client: TestClient) -> list[tuple[str, bool, str]]:
    """Memastikan masukan tidak valid ditolak lewat HTTP, bukan hanya lewat modul."""
    base = [
        {"date": "2024-12-01", "student": "Uji", "category": "Food", "amount": 100.0}
    ]

    def detail_of(response) -> str:
        try:
            return str(response.json().get("detail", ""))
        except ValueError:
            return response.text[:120]

    cases = (
        (
            "Nominal negatif ditolak 422",
            {
                "student": "Uji",
                "transactions": base
                + [
                    {
                        "date": "2024-12-02",
                        "student": "Uji",
                        "category": "Food",
                        "amount": -5.0,
                    }
                ],
            },
            "negatif",
        ),
        (
            "Kategori tak dikenal ditolak 422",
            {
                "student": "Uji",
                "transactions": base
                + [
                    {
                        "date": "2024-12-02",
                        "student": "Uji",
                        "category": "Jajan",
                        "amount": 5.0,
                    }
                ],
            },
            "tidak dikenal",
        ),
        (
            "Tanggal tidak valid ditolak 422",
            {
                "student": "Uji",
                "transactions": [
                    {
                        "date": "2024-13-45",
                        "student": "Uji",
                        "category": "Food",
                        "amount": 5.0,
                    }
                ],
            },
            "",
        ),
        (
            "Metode tak dikenal ditolak 422",
            {"student": "Aarav", "method": "random_forest"},
            "",
        ),
        (
            "Bidang tak dikenal ditolak 422",
            {"student": "Aarav", "methods": "ml"},
            "",
        ),
        ("Permintaan tanpa student ditolak 422", {}, ""),
    )

    checks: list[tuple[str, bool, str]] = []
    for name, body, expected_fragment in cases:
        response = client.post("/recommend", json=body)
        detail = detail_of(response)
        passed = response.status_code == 422 and expected_fragment in detail
        checks.append((name, passed, f"kode {response.status_code}: {detail[:80]}"))

    short = client.post("/recommend", json={"student": "Uji", "transactions": base})
    short_entry = short.json().get("recommendations", [{}])[0]
    checks.append(
        (
            "Riwayat < 28 hari => 200 + INSUFFICIENT_HISTORY",
            short.status_code == 200
            and short_entry.get("status") == recommendation.STATUS_INSUFFICIENT_HISTORY
            and short_entry.get("predicted_total_expense_7d") is None,
            f"riwayat {short_entry.get('history_days')} hari",
        )
    )
    checks.append(
        (
            "Entri ditolak tetap memuat 22 kunci",
            len(short_entry) == EXPECTED_ENTRY_KEYS
            and bool(short_entry.get("model_status"))
            and bool(short_entry.get("usage_warning")),
            f"{len(short_entry)} kunci",
        )
    )

    unknown = client.post("/recommend", json={"student": "TidakAda"})
    unknown_entry = unknown.json().get("recommendations", [{}])[0]
    checks.append(
        (
            "Mahasiswa tak dikenal => 200 + riwayat 0",
            unknown.status_code == 200
            and unknown_entry.get("status") == recommendation.STATUS_INSUFFICIENT_HISTORY
            and unknown_entry.get("history_days") == 0,
            f"riwayat {unknown_entry.get('history_days')} hari",
        )
    )

    predict_short = client.post(
        "/predict", json={"student": "Uji", "transactions": base}
    )
    predict_entry = predict_short.json().get("predictions", [{}])[0]
    checks.append(
        (
            "/predict riwayat < 28 hari => 200 + null",
            predict_short.status_code == 200
            and predict_entry.get("status")
            == recommendation.STATUS_INSUFFICIENT_HISTORY
            and predict_entry.get("predicted_total_expense_7d") is None,
            f"riwayat {predict_entry.get('history_days')} hari",
        )
    )
    return checks


def decision_checks(
    client: TestClient, golden: dict
) -> list[tuple[str, bool, str]]:
    """Memeriksa batas keputusan D3 dan kesiapan layanan."""
    payload = client.post("/recommend", json={"student": "Aarav"}).json()
    entries = payload["recommendations"]
    checks: list[tuple[str, bool, str]] = [
        (
            "Setiap entri membawa model_status dan usage_warning",
            bool(entries)
            and all(
                entry["model_status"] and entry["usage_warning"] for entry in entries
            ),
            f"{len(entries)} entri lengkap",
        )
    ]

    serialized = json.dumps(payload, ensure_ascii=False).lower()
    found = [word for word in FORBIDDEN_ACTION_WORDS if word in serialized]
    checks.append(
        (
            "Tidak ada saran tindakan (D3)",
            not found,
            "bersih" if not found else "ditemukan: " + ", ".join(found),
        )
    )

    again = client.post("/recommend", json={"student": "Aarav"}).json()
    checks.append(
        (
            "Dua permintaan identik",
            canonical(payload) == canonical(again),
            "dokumen identik",
        )
    )

    health = client.get("/health")
    health_payload = health.json() if health.status_code == 200 else {}
    checks.append(
        (
            "/health siap",
            health.status_code == 200 and health_payload.get("status") == "ok",
            f"kode {health.status_code}, model "
            f"{health_payload.get('model', {}).get('name')}",
        )
    )

    openapi = client.get("/openapi.json").json()
    paths = set(openapi.get("paths", {}))
    checks.append(
        (
            "OpenAPI memuat /predict dan /recommend",
            {"/predict", "/recommend"} <= paths,
            ", ".join(sorted(paths)),
        )
    )
    checks.append(
        (
            "Versi OpenAPI = schema_version golden",
            openapi.get("info", {}).get("version") == golden["schema_version"],
            str(openapi.get("info", {}).get("version")),
        )
    )
    return checks


def main() -> int:
    """Menjalankan seluruh pemeriksaan lapisan API."""
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    artifact = forecasting.load_artifact(MODEL_PATH)
    client = TestClient(app)

    checks = contract_checks(golden)
    checks.extend(recommendation_parity_checks(client, golden))
    with tempfile.TemporaryDirectory() as directory:
        checks.extend(cli_parity_checks(client, Path(directory)))
    checks.extend(prediction_checks(client, artifact, golden))
    checks.extend(client_payload_checks(client, golden))
    checks.extend(rejection_checks(client))
    checks.extend(decision_checks(client, golden))

    print("=" * 90)
    print("VERIFIKASI LAPISAN API (API = MODUL = CLI = GOLDEN FILE)")
    print("=" * 90)
    width = max(len(name) for name, _, _ in checks)
    for name, passed, detail in checks:
        status = "LULUS" if passed else "GAGAL"
        print(f"[{status:5s}] {name:<{width}}  {detail}")

    failed = [name for name, passed, _ in checks if not passed]
    print("-" * 90)
    print(f"Total pemeriksaan : {len(checks)}")
    print(f"Lulus             : {len(checks) - len(failed)}")
    print(f"Gagal             : {len(failed)}")
    if failed:
        print("Gagal pada        : " + ", ".join(failed))
        return 1
    print(
        "Seluruh pemeriksaan lulus: lapisan API tidak menambah logika hitung dan "
        "tidak mengubah bentuk kontrak."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
