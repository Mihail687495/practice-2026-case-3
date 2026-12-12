import io
import os
import re
import zipfile
from collections import Counter
import numpy as np
import pandas as pd

# Путь к распакованной директории с дампом БД
DB_DIR = r"C:\Users\rshch\OneDrive\Desktop\db"
STRUCT_DIR = os.path.join(DB_DIR, "db_structure")


def get_columns(table_name):
    """Считывает названия столбцов из файла схемы db_structure."""
    struct_path = os.path.join(STRUCT_DIR, table_name)
    with open(struct_path, mode="r", encoding="utf-8-sig") as f:
        return f.readline().strip().split(";")


def main():

    print("Анализ гипотез Базе данных")


    #Загрузка пользователей и заказов
    users = pd.read_csv(
        os.path.join(DB_DIR, "users.csv"),
        sep=";",
        header=None,
        names=get_columns("users.csv"),
        usecols=["id", "created_at", "trial_used_at", "is_was_guest", "appmetrica_device_id"],
    )
    orders = pd.read_csv(
        os.path.join(DB_DIR, "orders.csv"),
        sep=";",
        header=None,
        names=get_columns("orders.csv"),
    )

    users["reg_dt"] = pd.to_datetime(users["created_at"], errors="coerce")
    orders["ord_dt"] = pd.to_datetime(orders["created_at"], errors="coerce")

    paid_full = orders[(orders["status"] == "paid") & (orders["trial"] == "f")].sort_values("ord_dt")
    paid_trial = orders[(orders["status"] == "paid") & (orders["trial"] == "t")].sort_values("ord_dt")

    trial_users_set = set(paid_trial["user_id"])
    paid_users_set = set(paid_full["user_id"])

    #Гипотеза 1: Мультиаккаунтинг
    print("\n[ГИПОТЕЗА 1] Мультиаккаунтинг, триал-абьюз и идентификация устройств")
    empty_appmetrica = users["appmetrica_device_id"].isna().mean() * 100
    print(f"  Пропуски в users.appmetrica_device_id: {empty_appmetrica:.1f}%")

    dev_df = pd.read_csv(
        os.path.join(DB_DIR, "devices.csv"),
        sep=";",
        header=None,
        names=get_columns("devices.csv"),
        usecols=["user_id", "device_identifier", "client_type", "brand"],
    )
    acc_per_dev = dev_df.groupby("device_identifier")["user_id"].nunique()
    print(f"  Уникальных device_identifier: {len(acc_per_dev)} (макс. аккаунтов на 1 ID: {acc_per_dev.max()})")
    print(f"  Топ-3 device_identifier (сборки Android): {acc_per_dev.sort_values(ascending=False).head(3).to_dict()}")

    spm = pd.read_csv(
        os.path.join(DB_DIR, "saved_payment_methods.csv"),
        sep=";",
        header=None,
        names=get_columns("saved_payment_methods.csv"),
        usecols=["user_id", "card_info"],
    )
    real_cards = spm[spm["card_info"].notna() & (spm["card_info"].astype(str).str.len() > 4)]
    card_users = real_cards.groupby("card_info")["user_id"].nunique()
    multi_cards = card_users[card_users >= 2]
    abuse_card_users = set(real_cards[real_cards["card_info"].isin(multi_cards.index)]["user_id"])
    print(
        f"  Реальных банковских карт с >=2 аккаунтами: {len(multi_cards)} "
        f"(аккаунтов: {len(abuse_card_users)}, из них с триалом: {len(abuse_card_users & trial_users_set)})"
    )

    ip_users = {}
    for chunk in pd.read_csv(
        os.path.join(DB_DIR, "sessions.csv"),
        sep=";",
        header=None,
        names=get_columns("sessions.csv"),
        usecols=["user_id", "ip_address"],
        chunksize=1_000_000,
    ):
        for ip, uid in zip(chunk["ip_address"].dropna(), chunk["user_id"]):
            s = ip_users.setdefault(ip, set())
            if len(s) < 15:
                s.add(uid)
    ip_sizes = pd.Series({k: len(v) for k, v in ip_users.items()})
    print(f"  IP-адресов с >=5 аккаунтами: {(ip_sizes >= 5).sum()} | с >=10 аккаунтами: {(ip_sizes >= 10).sum()}")

    # --- Гипотеза 2: Воронка покупки
    print("\n[ГИПОТЕЗА 2] Путь от регистрации до первой оплаты (триал vs прямой вход)")
    first_paid = paid_full.groupby("user_id").first().reset_index()[["user_id", "ord_dt"]]
    first_trial = paid_trial.groupby("user_id").first().reset_index()[["user_id", "ord_dt"]].rename(
        columns={"ord_dt": "trial_dt"}
    )

    buyers = pd.merge(first_paid, users[["id", "reg_dt", "trial_used_at"]], left_on="user_id", right_on="id", how="left")
    buyers = pd.merge(buyers, first_trial, on="user_id", how="left")
    buyers["had_trial"] = buyers["trial_dt"].notna() | buyers["trial_used_at"].notna()
    buyers["days_from_reg"] = (buyers["ord_dt"] - buyers["reg_dt"]).dt.total_seconds() / 86400.0

    valid_days = buyers[buyers["days_from_reg"] >= 0]["days_from_reg"]
    print(f"  Всего уникальных платящих клиентов (полный тариф): {len(buyers)}")
    print(f"  Купили СРАЗУ без триала: {(~buyers['had_trial']).sum()} ({(~buyers['had_trial']).mean() * 100:.2f}%)")
    print(f"  Купили ПОСЛЕ триала:     {buyers['had_trial'].sum()} ({buyers['had_trial'].mean() * 100:.2f}%)")
    print(f"  Конверсия из оплаченного триала ({len(first_trial)}) в полный тариф: {buyers['trial_dt'].notna().sum() / len(first_trial) * 100:.2f}%")
    print(
        f"  Дней от регистрации до первой оплаты: медиана = {valid_days.median():.2f} дн., "
        f"P75 = {valid_days.quantile(0.75):.2f} дн., в первые 7 дней = {(valid_days <= 7).mean() * 100:.2f}%"
    )

    # --- Гпитоеза  3: Рекламная модель на бесплатном тарифе ---
    print("\n[ГИПОТЕЗА 3] Просмотр рекламы на бесплатном тарифе")
    adv_counts = {}
    for chunk in pd.read_csv(
        os.path.join(DB_DIR, "adv_view_history.csv"),
        sep=";",
        header=None,
        names=get_columns("adv_view_history.csv"),
        usecols=["user_id"],
        chunksize=1_000_000,
    ):
        for uid, cnt in chunk["user_id"].value_counts().items():
            adv_counts[uid] = adv_counts.get(uid, 0) + cnt

    adv_s = pd.Series(adv_counts)
    adv_buyers = len(set(adv_s.index) & paid_users_set)
    print(f"  Зрителей рекламы: {len(adv_s)} из {len(users)} ({len(adv_s) / len(users) * 100:.2f}%)")
    print(
        f"  Просмотров на зрителя: медиана = {adv_s.median():.1f}, среднее = {adv_s.mean():.1f}, "
        f"P75 = {adv_s.quantile(0.75):.1f}, P95 = {adv_s.quantile(0.95):.1f}, макс = {adv_s.max()}"
    )
    print(f"  Конверсия зрителей рекламы в оплату: {adv_buyers / len(adv_s) * 100:.2f}% (по всей базе: {len(buyers) / len(users) * 100:.2f}%)")

    # --- ГИПОТЕЗА 4: КЛИЕНТСКИЕ ИНЦИДЕНТЫ (logs.zip) ---
    print("\n[ГИПОТЕЗА 4] Анализ клиентских инцидентов и типовых ошибок (logs.zip)")
    app_errors = Counter()
    with zipfile.ZipFile(os.path.join(DB_DIR, "logs.zip"), "r") as zf:
        inner_zips = [n for n in zf.namelist() if n.endswith(".zip")]
        incident_users = {int(n.split("/")[1]) for n in inner_zips if n.split("/")[1].isdigit()}
        inc_paid = len(incident_users & paid_users_set)
        print(f"  Архивов инцидентов: {len(inner_zips)} от {len(incident_users)} уникальных пользователей")
        print(f"  Доля платящих среди отправивших логи: {inc_paid / len(incident_users) * 100:.2f}%")

        # Выборочный разбор первых 80 архивов для классификации ошибок клиента
        for zname in inner_zips[:80]:
            with zipfile.ZipFile(io.BytesIO(zf.read(zname)), "r") as izf:
                for fn in izf.namelist():
                    if fn.endswith(".log") or "peepster_logs" in fn:
                        for line in izf.read(fn).decode("utf-8", errors="ignore").splitlines():
                            if "[E]" in line or "ErrorType:" in line or "Exception:" in line:
                                clean = re.sub(r"\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}[\.\d]*", "", line)
                                clean = re.sub(r"\d+\.\d+\.\d+\.\d+(:\d+)?", "<IP>", clean)
                                app_errors[clean.strip()[:120]] += 1

    print("  Топ-5 ошибок клиентского приложения (по выборке 80 архивов):")
    for pat, cnt in app_errors.most_common(5):
        print(f"    {cnt:6d} | {pat}")

    # --- ГИПОТЕЗА 5: ПЛАТФОРМЕННЫЙ РАЗРЕЗ ---
    print("\n[ГИПОТЕЗА 5] Конверсия в триал и оплату по платформам")
    user_plat = dev_df.drop_duplicates("user_id")[["user_id", "client_type", "brand"]].copy()
    is_huawei = user_plat["brand"].fillna("").str.lower().str.contains("huawei|honor")
    user_plat["platform"] = np.where(is_huawei, "Android (Huawei/Honor)", user_plat["client_type"])
    user_plat["is_trial"] = user_plat["user_id"].isin(trial_users_set)
    user_plat["is_paid"] = user_plat["user_id"].isin(paid_users_set)

    plat_stats = user_plat.groupby("platform").agg(
        users=("user_id", "count"),
        trial_rate=("is_trial", lambda x: round(x.mean() * 100, 2)),
        paid_rate=("is_paid", lambda x: round(x.mean() * 100, 2)),
    )
    print(plat_stats[plat_stats["users"] > 10].to_string())

    # --- ГИПОТЕЗА 6: КОНВЕРСИЯ ПЛАТЕЖЕЙ В ORDERS.CSV ---
    print("\n[ГИПОТЕЗА 6] Потери на этапе оплаты заказов (orders.csv)")
    ord_status = orders["status"].value_counts()
    for st, cnt in ord_status.items():
        print(f"  Статус {st:8s}: {cnt:6d} ({cnt / len(orders) * 100:.2f}%)")


main()
