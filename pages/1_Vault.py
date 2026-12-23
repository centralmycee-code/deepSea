"""Page 1: Encrypted Digital Image Vault (decluttered)."""

from __future__ import annotations

from cryptography.fernet import InvalidToken
import streamlit as st

from deepguard.auth import render_auth_gate
from deepguard.db import init_db
from deepguard.theme import explainer, hero, inject_theme
from deepguard.vault import (
    MISSING_FERNET_KEY_MSG,
    VaultKeyMissingError,
    VaultValidationError,
    add_vault_image,
    delete_vault_image,
    get_fernet,
    get_vault_image_bytes,
    has_fernet_key,
    list_vault_images,
    set_vault_image_public_test_mark,
)

st.set_page_config(page_title="DeepGuard — Vault", page_icon="🔐", layout="wide")


def main() -> None:
    init_db()
    inject_theme("vault")

    user = render_auth_gate()
    if user is None:
        return

    hero(
        "Image Vault",
        "Encrypt reference photos per account and generate fingerprints for look-alike detection.",
    )

    key_ready = has_fernet_key()
    if not key_ready:
        st.error(MISSING_FERNET_KEY_MSG)

    with st.container(border=True):
        uploaded_files = st.file_uploader(
            "Upload images (PNG, JPG, JPEG, WEBP — max 10 MB each)",
            type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
            help="Originals are Fernet-encrypted before database storage and isolated to your user ID.",
        )
        mark_public_test = st.checkbox(
            "Mark as 'test image, safe to share publicly' (default OFF)",
            value=False,
            help="Required only if you opt into external reverse-image search on the Scan page.",
        )
        if uploaded_files and st.button("Encrypt & Store in Vault", type="primary"):
            try:
                get_fernet()
            except VaultKeyMissingError as exc:
                st.error(str(exc))
            else:
                for f in uploaded_files:
                    try:
                        rec = add_vault_image(
                            user["id"], f.name, f.getvalue(), is_public_test_image=mark_public_test
                        )
                        st.success(f"Stored **{rec['filename']}** (`{rec['image_id'][:8]}...`).")
                    except (VaultValidationError, VaultKeyMissingError) as exc:
                        st.error(f"{f.name}: {exc}")

    items = list_vault_images(user["id"])
    st.subheader(f"Stored Images ({len(items)})")
    if not items:
        st.caption("No images stored yet.")
    else:
        for item in items:
            is_pub = bool(item.get("is_public_test_image"))
            scope = "public test" if is_pub else "private"
            with st.expander(f"{item['filename']}  ·  {scope}  ·  {item['uploaded_at'][:19]} UTC", expanded=False):
                col1, col2 = st.columns([1, 2.2])
                with col1:
                    try:
                        raw = get_vault_image_bytes(user["id"], item["image_id"])
                    except (VaultKeyMissingError, InvalidToken) as exc:
                        raw = None
                        st.error(f"Cannot decrypt image: {exc}")
                    if raw is not None:
                        st.image(raw, caption=item["filename"], width=190)
                with col2:
                    st.write(
                        f"**ID:** `{item['image_id']}` · **Format:** `{item['mime_format']}` · "
                        f"**Size:** `{item['size_bytes']:,} B`"
                    )
                    m1, m2 = st.columns(2)
                    with m1:
                        st.text_input(
                            "SHA-256",
                            value=item["sha256"],
                            disabled=True,
                            key=f"sha_view_{item['image_id']}",
                            help="Exact 256-bit cryptographic digest of the original file bytes.",
                        )
                    with m2:
                        st.text_input(
                            "64-bit pHash",
                            value=item["phash64"],
                            disabled=True,
                            key=f"ph_view_{item['image_id']}",
                            help="Perceptual fingerprint that stays similar across resizing, cropping, or recompression.",
                        )
                    b1, b2 = st.columns(2)
                    with b1:
                        lbl = (
                            "Revoke 'test image, safe to share publicly'"
                            if is_pub
                            else "Mark 'test image, safe to share publicly'"
                        )
                        if st.button(lbl, key=f"pub_{item['image_id']}"):
                            set_vault_image_public_test_mark(user["id"], item["image_id"], not is_pub)
                            st.rerun()
                    with b2:
                        if st.button("Delete Image", key=f"del_{item['image_id']}"):
                            if delete_vault_image(user["id"], item["image_id"]):
                                st.rerun()

    explainer(
        "Each uploaded file is validated as a genuine image, fingerprinted with SHA-256 (exact byte match) "
        "and a 64-bit DCT perceptual hash (visual similarity), and encrypted with Fernet AES before saving. "
        "Private vault photos are blocked from external reverse-image uploads unless explicitly marked safe to share."
    )


if __name__ == "__main__":
    main()
