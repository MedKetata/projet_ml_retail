from pathlib import Path
import sys
import pandas as pd
import streamlit as st

# ----------------------------------------------------------
# Résolution des imports du projet
# ----------------------------------------------------------
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

for p in [str(PROJECT_ROOT), str(SRC_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from predict import predict_one


# ----------------------------------------------------------
# Configuration page
# ----------------------------------------------------------
st.set_page_config(
    page_title="Retail ML App",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------------------------------
# CSS custom
# ----------------------------------------------------------
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(180deg, #0b1020 0%, #111827 100%);
}

[data-testid="stHeader"] {
    background: rgba(0,0,0,0);
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

h1, h2, h3 {
    color: #f8fafc !important;
}

p, label, div, span {
    color: #e5e7eb;
}

.section-box {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 18px;
    padding: 18px;
    margin-bottom: 18px;
    box-shadow: 0 6px 18px rgba(0,0,0,0.18);
}

.result-box {
    background: linear-gradient(90deg, rgba(37,99,235,0.18), rgba(124,58,237,0.18));
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 18px;
    padding: 18px;
    margin-top: 10px;
}

.stButton > button {
    width: 100%;
    border: none;
    border-radius: 12px;
    padding: 0.8rem 1rem;
    font-size: 1rem;
    font-weight: 700;
    color: white;
    background: linear-gradient(90deg, #2563eb, #7c3aed);
}

.stButton > button:hover {
    color: white;
    opacity: 0.95;
}

.small-note {
    color: #cbd5e1;
    font-size: 0.92rem;
}
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------
# Helpers
# ----------------------------------------------------------
def required_text(label: str, key: str):
    return st.text_input(label, value="", key=key)

def required_select(label: str, options: list, key: str):
    return st.selectbox(label, [""] + options, index=0, key=key)

def parse_int(value: str, field_name: str):
    value = value.strip()
    if value == "":
        raise ValueError(f"Le champ '{field_name}' est obligatoire.")
    try:
        return int(value)
    except ValueError:
        raise ValueError(f"Le champ '{field_name}' doit être un entier.")

def parse_float(value: str, field_name: str):
    value = value.strip().replace(",", ".")
    if value == "":
        raise ValueError(f"Le champ '{field_name}' est obligatoire.")
    try:
        return float(value)
    except ValueError:
        raise ValueError(f"Le champ '{field_name}' doit être un nombre.")

def parse_str(value: str, field_name: str):
    value = value.strip()
    if value == "":
        raise ValueError(f"Le champ '{field_name}' est obligatoire.")
    return value

def parse_choice(value: str, field_name: str):
    if value == "":
        raise ValueError(f"Le champ '{field_name}' est obligatoire.")
    return value


# ----------------------------------------------------------
# Header
# ----------------------------------------------------------
st.markdown("""
<div class="section-box">
    <h1>🛍️ Retail Customer Churn Prediction</h1>
    <p class="small-note">
        Interface Streamlit professionnelle pour saisir les features client et lancer la prédiction du modèle SVM.
    </p>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------
# Sidebar
# ----------------------------------------------------------
with st.sidebar:
    st.title("📌 Menu")
    st.write("Tous les champs doivent être remplis avant la prédiction.")
    st.info(
        "Le pipeline applique automatiquement le parsing, le preprocessing, le feature engineering, "
        "l’encodage, la réduction, le scaling et la prédiction."
    )

# ----------------------------------------------------------
# Formulaire
# ----------------------------------------------------------
with st.form("retail_prediction_form"):

    st.markdown("## 🔢 Features numériques")

    n1, n2, n3 = st.columns(3)

    with n1:
        customer_id = required_text("CustomerID", "customer_id")
        recency = required_text("Recency", "recency")
        frequency = required_text("Frequency", "frequency")
        monetary_total = required_text("MonetaryTotal", "monetary_total")
        monetary_avg = required_text("MonetaryAvg", "monetary_avg")
        monetary_std = required_text("MonetaryStd", "monetary_std")
        monetary_min = required_text("MonetaryMin", "monetary_min")
        monetary_max = required_text("MonetaryMax", "monetary_max")
        total_quantity = required_text("TotalQuantity", "total_quantity")

    with n2:
        avg_qty_per_trans = required_text("AvgQtyPerTrans", "avg_qty_per_trans")
        min_quantity = required_text("MinQuantity", "min_quantity")
        max_quantity = required_text("MaxQuantity", "max_quantity")
        customer_tenure = required_text("CustomerTenure", "customer_tenure")
        first_purchase = required_text("FirstPurchase", "first_purchase")
        preferred_day = required_text("PreferredDay", "preferred_day")
        preferred_hour = required_text("PreferredHour", "preferred_hour")
        preferred_month = required_text("PreferredMonth", "preferred_month")
        weekend_ratio = required_text("WeekendRatio", "weekend_ratio")

    with n3:
        avg_days_between = required_text("AvgDaysBetween", "avg_days_between")
        unique_products = required_text("UniqueProducts", "unique_products")
        unique_desc = required_text("UniqueDesc", "unique_desc")
        avg_prod_per_trans = required_text("AvgProdPerTrans", "avg_prod_per_trans")
        unique_countries = required_text("UniqueCountries", "unique_countries")
        neg_qty_count = required_text("NegQtyCount", "neg_qty_count")
        zero_price_count = required_text("ZeroPriceCount", "zero_price_count")
        cancelled_trans = required_text("CancelledTrans", "cancelled_trans")
        return_ratio = required_text("ReturnRatio", "return_ratio")

    n4, n5, n6 = st.columns(3)

    with n4:
        total_trans = required_text("TotalTrans", "total_trans")
        unique_invoices = required_text("UniqueInvoices", "unique_invoices")
        avg_lines_per_inv = required_text("AvgLinesPerInv", "avg_lines_per_inv")

    with n5:
        age = required_text("Age", "age")
        support_tickets = required_text("SupportTickets", "support_tickets")
        satisfaction = required_text("Satisfaction", "satisfaction")

    with n6:
        registration_date = required_text("RegistrationDate", "registration_date")
        last_login_ip = required_text("LastLoginIP", "last_login_ip")

    st.markdown("## 🏷️ Features catégorielles")

    c1, c2, c3 = st.columns(3)

    with c1:
        rfm_segment = required_select(
            "RFMSegment",
            ["Champions", "Fidèles", "Potentiels", "Dormants"],
            "rfm_segment"
        )
        age_category = required_select(
            "AgeCategory",
            ["18-24", "25-34", "35-44", "45-54", "55-64", "65+", "Inconnu"],
            "age_category"
        )
        spending_cat = required_select(
            "SpendingCat",
            ["Low", "Medium", "High", "VIP"],
            "spending_cat"
        )
        customer_type = required_select(
            "CustomerType",
            ["Hyperactif", "Régulier", "Occasionnel", "Nouveau", "Perdu"],
            "customer_type"
        )

    with c2:
        favorite_season = required_select(
            "FavoriteSeason",
            ["Hiver", "Printemps", "Été", "Automne"],
            "favorite_season"
        )
        preferred_time = required_select(
            "PreferredTime",
            ["Matin", "Midi", "Après-midi", "Soir", "Nuit"],
            "preferred_time"
        )
        region = required_select(
            "Region",
            ["UK", "Europe North", "Europe South", "Europe East", "Europe Central", "Asie", "Autre"],
            "region"
        )
        loyalty_level = required_select(
            "LoyaltyLevel",
            ["Nouveau", "Jeune", "Établi", "Ancien", "Inconnu"],
            "loyalty_level"
        )

    with c3:
        churn_risk = required_select(
            "ChurnRisk",
            ["Faible", "Moyen", "Élevé", "Critique"],
            "churn_risk"
        )
        weekend_pref = required_select(
            "WeekendPref",
            ["Weekend", "Semaine", "Inconnu"],
            "weekend_pref"
        )
        basket_size = required_select(
            "BasketSize",
            ["Petit", "Moyen", "Grand", "Inconnu"],
            "basket_size"
        )
        prod_diversity = required_select(
            "ProdDiversity",
            ["Spécialisé", "Modéré", "Explorateur"],
            "prod_diversity"
        )

    c4, c5 = st.columns(2)

    with c4:
        gender = required_select("Gender", ["M", "F", "Unknown"], "gender")
        account_status = required_select(
            "AccountStatus",
            ["Active", "Suspended", "Pending", "Closed"],
            "account_status"
        )

    with c5:
        country = required_text("Country", "country")
        newsletter = required_select("Newsletter", ["Yes"], "newsletter")

    submitted = st.form_submit_button("🚀 Lancer la prédiction")


# ----------------------------------------------------------
# Prédiction
# ----------------------------------------------------------
if submitted:
    try:
        input_data = {
    "CustomerID": parse_int(customer_id, "CustomerID"),
    "Recency": parse_int(recency, "Recency"),
    "Frequency": parse_int(frequency, "Frequency"),
    "MonetaryTotal": parse_float(monetary_total, "MonetaryTotal"),
    "MonetaryAvg": parse_float(monetary_avg, "MonetaryAvg"),
    "MonetaryStd": parse_float(monetary_std, "MonetaryStd"),
    "MonetaryMin": parse_float(monetary_min, "MonetaryMin"),
    "MonetaryMax": parse_float(monetary_max, "MonetaryMax"),
    "TotalQuantity": parse_int(total_quantity, "TotalQuantity"),
    "AvgQuantityPerTransaction": parse_float(avg_qty_per_trans, "AvgQtyPerTrans"),
    "MinQuantity": parse_int(min_quantity, "MinQuantity"),
    "MaxQuantity": parse_int(max_quantity, "MaxQuantity"),
    "CustomerTenureDays": parse_int(customer_tenure, "CustomerTenure"),
    "FirstPurchaseDaysAgo": parse_int(first_purchase, "FirstPurchase"),
    "PreferredDayOfWeek": parse_int(preferred_day, "PreferredDay"),
    "PreferredHour": parse_int(preferred_hour, "PreferredHour"),
    "PreferredMonth": parse_int(preferred_month, "PreferredMonth"),
    "WeekendPurchaseRatio": parse_float(weekend_ratio, "WeekendRatio"),
    "AvgDaysBetweenPurchases": parse_float(avg_days_between, "AvgDaysBetween"),
    "UniqueProducts": parse_int(unique_products, "UniqueProducts"),
    "UniqueDescriptions": parse_int(unique_desc, "UniqueDesc"),
    "AvgProductsPerTransaction": parse_float(avg_prod_per_trans, "AvgProdPerTrans"),
    "UniqueCountries": parse_int(unique_countries, "UniqueCountries"),
    "NegativeQuantityCount": parse_int(neg_qty_count, "NegQtyCount"),
    "ZeroPriceCount": parse_int(zero_price_count, "ZeroPriceCount"),
    "CancelledTransactions": parse_int(cancelled_trans, "CancelledTrans"),
    "ReturnRatio": parse_float(return_ratio, "ReturnRatio"),
    "TotalTransactions": parse_int(total_trans, "TotalTrans"),
    "UniqueInvoices": parse_int(unique_invoices, "UniqueInvoices"),
    "AvgLinesPerInvoice": parse_float(avg_lines_per_inv, "AvgLinesPerInv"),
    "Age": parse_float(age, "Age"),
    "SupportTicketsCount": parse_float(support_tickets, "SupportTickets"),
    "SatisfactionScore": parse_float(satisfaction, "Satisfaction"),
    "RFMSegment": parse_choice(rfm_segment, "RFMSegment"),
    "AgeCategory": parse_choice(age_category, "AgeCategory"),
    "SpendingCategory": parse_choice(spending_cat, "SpendingCat"),
    "CustomerType": parse_choice(customer_type, "CustomerType"),
    "FavoriteSeason": parse_choice(favorite_season, "FavoriteSeason"),
    "PreferredTimeOfDay": parse_choice(preferred_time, "PreferredTime"),
    "Region": parse_choice(region, "Region"),
    "LoyaltyLevel": parse_choice(loyalty_level, "LoyaltyLevel"),
    "ChurnRiskCategory": parse_choice(churn_risk, "ChurnRisk"),
    "WeekendPreference": parse_choice(weekend_pref, "WeekendPref"),
    "BasketSizeCategory": parse_choice(basket_size, "BasketSize"),
    "ProductDiversity": parse_choice(prod_diversity, "ProdDiversity"),
    "Gender": parse_choice(gender, "Gender"),
    "AccountStatus": parse_choice(account_status, "AccountStatus"),
    "Country": parse_str(country, "Country"),
    "NewsletterSubscribed": parse_choice(newsletter, "Newsletter"),
    "RegistrationDate": parse_str(registration_date, "RegistrationDate"),
    "LastLoginIP": parse_str(last_login_ip, "LastLoginIP"),
}

        result = predict_one(input_data)
        prediction_value = result.get("Prediction", "Inconnue")

        st.markdown("""
        <div class="result-box">
            <h2>✅ Résultat de prédiction</h2>
        </div>
        """, unsafe_allow_html=True)

        if prediction_value == 1:
            st.error("⚠️ Le modèle prédit : client en churn")
        else:
            st.success("🎉 Le modèle prédit : client fidèle")

        st.markdown("### Données envoyées / résultat")
        st.dataframe(pd.DataFrame([result]), use_container_width=True)

    except Exception as e:
        st.error(f"❌ Erreur : {e}")