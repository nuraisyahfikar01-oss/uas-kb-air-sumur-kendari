st.markdown(
        """
        <style>
        .pred-card {
            border: 1px solid #d0d7de;
            border-radius: 10px;
            padding: 14px 16px;
            background-color: #f8fafc;
        }
        .pred-label {
            font-size: 0.9rem;
            color: #475569;
            margin-bottom: 6px;
        }
        .pred-value {
            font-size: 1.35rem;
            font-weight: 700;
            color: #0f172a;
            line-height: 1.3;
            word-wrap: break-word;
            overflow-wrap: anywhere;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    label_lgbm = "Layak (1)" if pred_lgbm == 1 else "Tidak Layak (0)"
    label_ridge = "Layak (1)" if pred_ridge == 1 else "Tidak Layak (0)"

    m1, m2 = st.columns(2)
    with m1:
        st.markdown(
            f"""
            <div class="pred-card">
                <div class="pred-label">Prediksi LightGBM</div>
                <div class="pred-value">{label_lgbm}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""
            <div class="pred-card">
                <div class="pred-label">Prediksi Ridge Classifier</div>
                <div class="pred-value">{label_ridge}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
