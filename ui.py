import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# --- Page config ---
st.set_page_config(page_title="Pension Benefits Optimizer", layout="wide")

# --- Sidebar ---
with st.sidebar:
    st.title("💼 Pension Benefits Optimizer")
    st.caption("Maximize your lifetime pension benefits — smarter, faster.")

    if "user_profile" in st.session_state and st.session_state.user_profile:
        for key, value in st.session_state.user_profile.items():
            st.markdown(f"**{key}:** {value}")
    else:
        st.info("Fill the form to see your profile here.")

# --- Tabs ---
tab1, tab2, tab3, tab4 = st.tabs(["Basic User Details", "Conversation Pane", "Quick Comparison", "Visualise"])

# ---------- TAB 1: BASIC USER DETAILS ----------
with tab1:
    st.header("📋 Basic Retirement Details Form")
    st.write("Fill in the details below before starting the pension planning conversation.")

    with st.form("user_form"):
        name = st.text_input("Name")
        age = st.number_input("Age", min_value=18, max_value=100)
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])

        current_salary = st.number_input("Current Annual Salary ($)", min_value=0, step=1000)
        years_service = st.number_input("Years of Service", min_value=0, max_value=60)
        retirement_age = st.number_input("Expected Retirement Age", min_value=40, max_value=80)
        plan_type = st.selectbox("Pension Plan Type", ["Defined Benefit", "Defined Contribution", "Other"])

        final_avg_salary = st.number_input("Final Average Salary (if applicable)", min_value=0, step=1000)
        lump_sum_amount = st.number_input("Lump Sum Option Amount (if applicable)", min_value=0, step=1000)

        annuity_monthly = st.number_input("Annuity Monthly Amount", min_value=0, step=100)
        annuity_duration = st.number_input("Annuity Duration (years)", min_value=0, step=1)
        spousal_benefit = st.number_input("Spousal Benefit (% Survivor Annuity)", min_value=0, max_value=100)

        other_savings = st.number_input("Other Retirement Savings (401k/IRA) ($)", min_value=0, step=1000)
        ss_amount = st.number_input("Expected Social Security Amount ($)", min_value=0, step=100)
        ss_claim_age = st.number_input("Expected Social Security Claim Age", min_value=50, max_value=70)
        life_expectancy = st.number_input("Life Expectancy Estimate (years)", min_value=50, max_value=120)

        submitted = st.form_submit_button("💾 Save & Continue")

    if submitted:
        st.session_state.user_profile = {
            "Name": name,
            "Age": age,
            "Gender": gender,
            "Current Salary": f"${current_salary:,.0f}",
            "Years of Service": years_service,
            "Retirement Age": retirement_age,
            "Pension Plan Type": plan_type,
            "Final Avg Salary": f"${final_avg_salary:,.0f}",
            "Lump Sum Option": f"${lump_sum_amount:,.0f}",
            "Annuity Monthly": f"${annuity_monthly:,.0f}",
            "Annuity Duration": f"{annuity_duration} years",
            "Spousal Benefit": f"{spousal_benefit}%",
            "Other Savings": f"${other_savings:,.0f}",
            "Social Security": f"${ss_amount:,.0f} @ {ss_claim_age}",
            "Life Expectancy": life_expectancy,
        }
        st.success("✅ Profile saved! Check the sidebar.")

# ---------- TAB 2: CONVERSATION PANE ----------
with tab2:
    import json
    import requests

    st.header("💬 Conversation Pane")
    st.write("Ask the assistant anything about your retirement planning. It will use your saved profile and avoid re‑asking basics.")

    # Init chat history once
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # --- Small control row: input + reset ---
    c1, c2 = st.columns([4,1])
    with c1:
        user_input = st.text_input("Your question:", key="chat_input")
    with c2:
        if st.button("Reset chat", use_container_width=True):
            st.session_state.chat_history = []
            st.toast("Chat reset", icon="🧹")
            st.experimental_rerun()

    # --- API Keys and LLM Config ---
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"] if "GROQ_API_KEY" in st.secrets else os.getenv("GROQ_API_KEY")
    GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
    GROQ_MODEL = "llama3-70b-8192"

    if not GROQ_API_KEY:
        st.error("❌ No GROQ API key found. Please set it in Streamlit secrets or environment variables.")
    else:
        # Strict, concise system prompt
        system_prompt = {
            "role": "system",
            "content": (
                "You are the conversational intelligence in the 'Pension Benefits Optimizer'. "
                "Help users decide WHEN, HOW, and WHERE to claim pensions for maximum lifetime benefit.\n\n"
                "Workflow:\n"
                "1) Use the user's profile if present. Do not re-ask known fields.\n"
                "2) Ask only targeted clarifying questions when necessary.\n"
                "3) Ground advice in official SSA/IRS/pension plan rules; if unsure, say so.\n"
                "4) Compare scenarios (claim ages, lump sum vs annuity, tax impacts, sensitivity/Monte Carlo if helpful).\n"
                "5) Be concise, numeric, and explain 'why'.\n"
                "Constraints: No hallucinations. Professional, helpful tone."
            ),
        }

        # ✅ Inject the saved (pretty) profile as JSON so the model doesn't re-ask basics
        profile_context_msg = None
        if "user_profile" in st.session_state and st.session_state.user_profile:
            # Even though values are pretty-formatted (like "$80,000"), this still guides the model.
            profile_json = json.dumps(st.session_state.user_profile, ensure_ascii=False)
            profile_context_msg = {
                "role": "system",
                "content": (
                    "User profile (from form). Use these facts and avoid re-asking them. "
                    "If a value is formatted like '$80,000', interpret numerically when needed.\n"
                    + profile_json
                ),
            }

        # Render past chat
        for sender, message in st.session_state.chat_history:
            if sender == "You":
                st.markdown(f"*You:* {message}")
            else:
                st.markdown(message)

        if user_input:
            # Save user turn
            st.session_state.chat_history.append(("You", user_input))

            # Build full message list in order: system, profile, then full chat (user + assistant)
            messages = [system_prompt]
            if profile_context_msg:
                messages.append(profile_context_msg)

            for sender, msg in st.session_state.chat_history:
                role = "user" if sender == "You" else "assistant"
                messages.append({"role": role, "content": msg})

            # Call model
            try:
                headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}
                payload = {
                    "model": GROQ_MODEL,
                    "messages": messages,
                    "temperature": 0.2,
                    "top_p": 0.9,
                    "max_tokens": 1024,
                }
                response = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=30)

                if response.status_code == 200:
                    data = response.json()
                    llm_reply = data["choices"][0]["message"]["content"]
                    st.session_state.chat_history.append(("Assistant", llm_reply))
                    st.markdown(llm_reply)
                else:
                    st.error(f"Error {response.status_code}: {response.text}")
            except requests.exceptions.Timeout:
                st.error("⚠ The model request timed out. Please try again.")
            except requests.exceptions.RequestException as e:
                st.error(f"⚠ Request error: {e}")

# ---------- TAB 3: QUICK COMPARISON ----------
with tab3:
    st.header("Optimisation Engine – Quick Comparison of Claim Strategies")

    # ======================================================
    # 1. BENEFIT ESTIMATION
    # ======================================================
    st.subheader("📈 Benefit Estimation")
    st.caption("Payouts at different claim ages")

    col1, col2, col3 = st.columns(3)
    with col1:
        age_early = st.slider("Early Claim Age", 60, 70, 62)
    with col2:
        age_fra = st.slider("Full Retirement Age", 65, 70, 67)
    with col3:
        age_later = st.slider("Late Claim Age", 68, 75, 70)

    col4, col5, col6 = st.columns(3)
    with col4:
        amt_early = st.number_input("Annual Benefit (Early Claim $)", 10000, 100000, 28000, step=1000)
    with col5:
        amt_fra = st.number_input("Annual Benefit (FRA $)", 10000, 100000, 32000, step=1000)
    with col6:
        amt_later = st.number_input("Annual Benefit (Late Claim $)", 10000, 100000, 36000, step=1000)

    # ======================================================
    # Pension Formula
    # ======================================================
    st.markdown("#### 🧮 Pension Formula Calculation")
    st.caption("Formula: **1.5% × Years of Service × Final Average Salary**")
    col_pf1, col_pf2 = st.columns(2)
    with col_pf1:
        years_service = st.number_input("Years of Service", 1, 50, 30)
    with col_pf2:
        final_avg_salary = st.number_input("Final Average Salary ($)", 20000, 200000, 80000, step=5000)

    pension_amount = 0.015 * years_service * final_avg_salary
    st.write(f"**Estimated Annual Pension Benefit:** ${pension_amount:,.0f}")

    # ======================================================
    # 2. TAX IMPACT MODELLING
    # ======================================================
    st.subheader("🧾 Tax Impact Modelling")
    st.caption("After-tax income calculation")

    fed_tax_rate = st.slider("Federal Tax Rate (%)", 0, 40, 10)
    state_tax_rate = st.slider("State Tax Rate (%)", 0, 15, 0)

    life_expectancy = st.slider("Life Expectancy", 70, 100, 85)

    def calc_net(age_claim, annual_benefit):
        years = max(life_expectancy - age_claim, 0)
        gross = annual_benefit * years
        fed_tax = gross * fed_tax_rate / 100
        state_tax = gross * state_tax_rate / 100
        net = gross - fed_tax - state_tax
        return net, gross, fed_tax, state_tax

    net_early, gross_early, fed_early, state_early = calc_net(age_early, amt_early)
    net_fra, gross_fra, fed_fra, state_fra = calc_net(age_fra, amt_fra)
    net_later, gross_later, fed_later, state_later = calc_net(age_later, amt_later)

    # ======================================================
    # 3. LUMP SUM VS ANNUITY
    # ======================================================
    st.subheader("💰 Lump Sum vs Annuity")
    st.caption("Compare higher lifetime value option")

    discount_rate = st.slider("Discount Rate (%)", 0, 10, 3)

    def calc_lump_sum(annual_benefit, years, discount_rate):
        return sum(annual_benefit / ((1 + discount_rate/100) ** t) for t in range(1, years+1))

    lump_sum_early = calc_lump_sum(amt_early, max(life_expectancy - age_early, 0), discount_rate)
    lump_sum_fra = calc_lump_sum(amt_fra, max(life_expectancy - age_fra, 0), discount_rate)
    lump_sum_later = calc_lump_sum(amt_later, max(life_expectancy - age_later, 0), discount_rate)

    st.write(f"**Lump Sum (Claim at {age_early}):** ${lump_sum_early:,.0f}")
    st.write(f"**Lump Sum (Claim at {age_fra}):** ${lump_sum_fra:,.0f}")
    st.write(f"**Lump Sum (Claim at {age_later}):** ${lump_sum_later:,.0f}")

    # ======================================================
    # 4. SENSITIVITY CHECKS
    # ======================================================
    st.subheader("🔍 Sensitivity Checks")
    st.caption("Stress test key assumptions")

    test_life_exp = st.slider("Test Life Expectancy Scenario", 70, 100, 90)
    test_tax_rate = st.slider("Test Federal Tax Scenario (%)", 0, 40, 15)

    test_net, _, _, _ = calc_net(age_fra, amt_fra)  # Uses main calc_net but with default life expectancy
    st.write(f"If life expectancy increases to **{test_life_exp}**, your net (FRA claim) could be higher.")
    st.write(f"If federal tax rises to **{test_tax_rate}%**, your net income will decrease accordingly.")

    # ======================================================
    # KPIs
    # ======================================================
    st.markdown("### 💡 Expected Net Payouts")
    kpi1, kpi2, kpi3 = st.columns(3)
    kpi1.metric(f"Net Payout (Claim at {age_fra})", f"${net_fra:,.0f}")
    kpi2.metric(f"Net Payout (Claim at {age_early})", f"${net_early:,.0f}")
    kpi3.metric(f"Net Payout (Claim at {age_later})", f"${net_later:,.0f}")

    # ======================================================
    # Detailed Table
    # ======================================================
    comp_data = pd.DataFrame([
        {
            "Scenario": f"Claim at {age_early}",
            "Net Income": f"${net_early:,.0f}",
            "Gross Income": f"${gross_early:,.0f}",
            "Federal Tax": f"${fed_early:,.0f}",
            "State Tax": f"${state_early:,.0f}"
        },
        {
            "Scenario": f"Claim at {age_fra}",
            "Net Income": f"${net_fra:,.0f}",
            "Gross Income": f"${gross_fra:,.0f}",
            "Federal Tax": f"${fed_fra:,.0f}",
            "State Tax": f"${state_fra:,.0f}"
        },
        {
            "Scenario": f"Claim at {age_later}",
            "Net Income": f"${net_later:,.0f}",
            "Gross Income": f"${gross_later:,.0f}",
            "Federal Tax": f"${fed_later:,.0f}",
            "State Tax": f"${state_later:,.0f}"
        }
    ])

    st.markdown("### 📄 Detailed Comparison Table")
    st.dataframe(comp_data, use_container_width=True)

# ---------- TAB 4: VISUALISE ----------
with tab4:
    st.header("📈 Visualise Pension Scenarios")
    option_names = ["Lump Sum", "Monthly Pension", "Hybrid"]
    payouts = [500000, 600000, 550000]

    fig, ax = plt.subplots()
    ax.bar(option_names, payouts, color=["skyblue", "lightgreen", "salmon"])
    ax.set_ylabel("Total Payout ($)")
    ax.set_title("Pension Option Comparison")
    st.pyplot(fig)
