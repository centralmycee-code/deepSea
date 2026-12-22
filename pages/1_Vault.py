"""Page 1: Encrypted Digital Image Vault."""

from __future__ import annotations

import streamlit as st

from deepguard.auth import render_auth_gate
from deepguard.db import init_db
from deepguard.ui import render_environment_banners
from deepguard.vault import (
    VaultValidationError,
    add_vault_image,
    delete_vault_image,
    get_vault_image_bytes,
    list_vault_images,
)

st.set_page_config(page_title="DeepGuard — Image Vault", page_icon="🔐", layout="wide")


def main() -> None:
    init_db()
    render_environment_banners()
    st.header("Digital Image Vault")

    user = render_auth_gate()
    if user is None:
        st.info("Please sign in above to access your private image vault.")
        return

    st.caption(
        "Uploaded originals are validated, fingerprinted (SHA-256 + 64-bit pHash), "
        "Fernet-encrypted, and isolated per user."
    )

    uploaded_files = st.file_uploader(
        "Upload private images (PNG, JPG, JPEG, WEBP — max 10 MB each)",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
    )
    if uploaded_files and st.button("Encrypt & Store in Vault", type="primary"):
        for f in uploaded_files:
            try:
                record = add_vault_image(user["id"], f.name, f.getvalue())
                st.success(
                    f"Stored **{record['filename']}** (`{record['image_id']}`) "
                    f"— SHA-256: `{record['sha256'][:16]}...`, pHash64: `{record['phash64']}`"
                )
            except VaultValidationError as exc:
                st.error(f"{f.name}: {exc}")

    st.divider()
    st.subheader("Your Vault Images")
    items = list_vault_images(user["id"])
    if not items:
        st.info("Your vault is empty. Upload synthetic or consented images above.")
        return

    for item in items:
        with st.expander(f"{item['filename']} — {item['uploaded_at']}", expanded=False):
            col1, col2 = st.columns([1, 2])
            with col1:
                raw = get_vault_image_bytes(user["id"], item["image_id"])
                if raw is not None:
                    st.image(raw, caption=item["filename"], width=220)
            with col2:
                st.write(f"**Image ID:** `{item['image_id']}`")
                st.write(f"**UTC Timestamp:** `{item['uploaded_at']}`")
                st.write(f"**Format / Size:** `{item['mime_format']}` / `{item['size_bytes']} bytes`")
                st.write(f"**SHA-256:** `{item['sha256']}`")
                st.write(f"**64-bit pHash:** `{item['phash64']}`")
                if st.button("Delete Image & Records", key=f"del_{item['image_id']}"):
                    if delete_vault_image(user["id"], item["image_id"]):
                        st.success("Image and its vault records deleted.")
                        st.rerun()


if __name__ == "__main__":
    main()
