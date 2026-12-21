# Deploying DeepGuard to Streamlit Community Cloud

Follow these one-time browser steps to deploy `centralmycee-code/deepSea` directly from `main`:

1. Open [share.streamlit.io](https://share.streamlit.io) and sign in with your **GitHub** account.
2. Click **New app** (or **Create app**).
3. Select:
   - **Repository:** `centralmycee-code/deepSea`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Open **Advanced settings** and paste the contents of `secrets.toml.example` into the **Secrets** box (keep `DEMO_MODE = true` for the demo deployment).
5. Click **Deploy!** and wait for the build to complete.
6. Verify that the app loads with the `"Educational prototype, probabilistic results"` banner and the `"Skeleton deployment is live."` message.
