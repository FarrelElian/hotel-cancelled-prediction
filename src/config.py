"""Konfigurasi pusat: path, daftar fitur, tanggal split, seed."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "hotel_bookings.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
LOGS_DIR = ROOT / "logs"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_CSV = REPORTS_DIR / "metrics.csv"

TARGET = "is_canceled"
SEED = 42

# Split berdasarkan tanggal kedatangan (inklusif)
TRAIN_END = "2016-12-31"
VAL_END = "2017-04-30"

REQUIRED_COLUMNS = [
    "hotel", "is_canceled", "lead_time", "arrival_date_year", "arrival_date_month",
    "arrival_date_week_number", "arrival_date_day_of_month", "stays_in_weekend_nights",
    "stays_in_week_nights", "adults", "children", "babies", "meal", "country",
    "market_segment", "distribution_channel", "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "reserved_room_type", "assigned_room_type",
    "booking_changes", "deposit_type", "agent", "company", "days_in_waiting_list",
    "customer_type", "adr", "required_car_parking_spaces", "total_of_special_requests",
    "reservation_status", "reservation_status_date",
]

# Kolom yang SENGAJA tidak dipakai sebagai fitur (lihat dokumen rancangan)
LEAK_COLUMNS = ["reservation_status", "reservation_status_date"]
LATE_COLUMNS = ["assigned_room_type", "booking_changes", "days_in_waiting_list",
                "required_car_parking_spaces", "country"]
SPLIT_ONLY_COLUMNS = ["arrival_date_year"]
EXCLUDED_COLUMNS = LEAK_COLUMNS + LATE_COLUMNS + SPLIT_ONLY_COLUMNS

NUM_MAIN = [
    "lead_time", "arrival_date_week_number", "arrival_date_day_of_month",
    "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "babies",
    "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
    "total_of_special_requests", "total_nights", "total_guests", "has_company",
]
CAT_MAIN = [
    "hotel", "arrival_date_month", "meal", "market_segment", "distribution_channel",
    "reserved_room_type", "customer_type", "agent", "company",
]

FEATURE_SETS = {
    # model utama: tanpa deposit_type dan adr
    "main": (NUM_MAIN, CAT_MAIN),
    # ablasi E4: tambahkan satu per satu
    "plus_deposit": (NUM_MAIN, CAT_MAIN + ["deposit_type"]),
    "plus_adr": (NUM_MAIN + ["adr"], CAT_MAIN),
    # ablasi E5: buang kolom yang bisa berubah setelah booking
    "reduced": (
        [c for c in NUM_MAIN if c != "total_of_special_requests"],
        [c for c in CAT_MAIN if c != "customer_type"],
    ),
    "no_requests": ([c for c in NUM_MAIN if c != "total_of_special_requests"], CAT_MAIN),
    "no_customer_type": (NUM_MAIN, [c for c in CAT_MAIN if c != "customer_type"]),
}

MODEL_MODULES = {
    "xgb": "src.model_xgb",
    "fnn": "src.model_fnn",
    "tabnet": "src.model_tabnet",
}

# Label tampilan untuk antarmuka web
FEATURE_LABELS = {
    "lead_time": "Jarak pemesanan ke kedatangan (hari)",
    "arrival_date_week_number": "Minggu kedatangan",
    "arrival_date_day_of_month": "Tanggal kedatangan",
    "arrival_date_month": "Bulan kedatangan",
    "stays_in_weekend_nights": "Malam akhir pekan",
    "stays_in_week_nights": "Malam hari kerja",
    "adults": "Jumlah dewasa",
    "children": "Jumlah anak",
    "babies": "Jumlah bayi",
    "is_repeated_guest": "Tamu berulang",
    "previous_cancellations": "Pembatalan sebelumnya",
    "previous_bookings_not_canceled": "Booking sebelumnya yang tidak batal",
    "total_of_special_requests": "Permintaan khusus",
    "total_nights": "Total malam menginap",
    "total_guests": "Total tamu",
    "has_company": "Dipesan lewat perusahaan",
    "hotel": "Tipe hotel",
    "meal": "Paket makan",
    "market_segment": "Segmen pasar",
    "distribution_channel": "Kanal distribusi",
    "reserved_room_type": "Tipe kamar dipesan",
    "customer_type": "Tipe pelanggan",
    "agent": "Agen",
    "company": "Perusahaan",
    "deposit_type": "Tipe deposit",
    "adr": "Tarif harian rata-rata",
}
