import streamlit as st

st.set_page_config(
    page_title="DeepGuard — Educational Deepfake Search Prototype",
    page_icon="🛡️",
    layout="wide",
)


def is_demo_mode() -> bool:
    """Return whether DEMO_MODE is enabled (defaults to True)."""
    try:
        return bool(st.secrets.get("DEMO_MODE", True))
    except Exception:
        return True


def render_banner() -> None:
    """Render the persistent educational disclaimer banner."""
    st.info("Educational prototype, probabilistic results", icon="ℹ️")


def main() -> None:
    render_banner()
    st.title("DeepGuard")
    st.caption(
        "Educational final-year prototype for consenting surface/dark-web "
        "deepfake discovery and simulated NCCIA (Pakistan) evidence reporting."
    )

    demo_mode = is_demo_mode()
    st.sidebar.header("Configuration")
    st.sidebar.write(f"Mode: **{'Demo' if demo_mode else 'Live'}**")

    st.success(
        "Skeleton deployment is live. Feature modules will be added via "
        "sequential pull requests."
    )


if __name__ == "__main__":
    main()
