"""Page 1: Encrypted Digital Image Vault with plain-language guidance."""

from __future__ import annotations

import streamlit as st

from deepguard.auth import render_auth_gate
from deepguard.db import init_db
from deepguard.theme import explainer, hero, inject_theme, status_badge, step_card
from deepguard.ui import render_environment_banners
from deepguard.vault import (
    VaultValidationError,
    add_vault_image,
    delete_vault_image,
    get_vault_image_bytes,
    list_vault_images,
    set_vault_image_public_test_mark,
)

st.set_page_config(page_title="DeepGuard — 1 · Image Vault", page_icon="🔐", layout="wide")


def main() -> None:
    init_db()
    inject_theme("vault")
    render_environment_banners()

    user = render_auth_gate()
    if user is None:
        return

    hero(
        "1 · Encrypted Image Vault",
        "Lock your reference photos with account-isolated encryption and generate fingerprints for matching.",
        badge_text="STAGE 1 OF 4 · PRIVATE STORAGE",
    )
    explainer(
        "What this page does",
        "Encrypts and stores your reference photos so only your signed-in account can view or scan them. "
        "Each photo automatically gets an exact file seal (SHA-256) and a visual look-alike fingerprint "
        "(64-bit pHash) so DeepGuard can spot cropped, resized, or edited copies later.",
        next_page="pages/2_Audit.py",
        next_label="Next step: 2 · Audit →",
    )

    step_card(
        "A",
        "Upload & Encrypt Reference Photos",
        "Choose synthetic or consented PNG, JPG, or WEBP images (up to 10 MB each). Originals are encrypted "
        "before touching the local database.",
        badge_html=status_badge("Fernet AES-128", "ok"),
    )

    uploaded_files = st.file_uploader(
        "Select images to encrypt (PNG, JPG, JPEG, WEBP — max 10 MB each)",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        help="Files are verified as real images, fingerprinted in memory, and encrypted immediately.",
    )
    mark_public_test = st.checkbox(
        "Mark uploaded image(s) as: 'test image, safe to share publicly' (OFF by default)",
        value=False,
        help=(
            "Leave OFF for private photos. Only images explicitly given this mark can ever be sent "
            "to an external reverse-image search API on the Scan page."
        ),
    )
    if uploaded_files and st.button("Encrypt & Store in Vault", type="primary"):
        for f in uploaded_files:
            try:
                record = add_vault_image(
                    user["id"], f.name, f.getvalue(), is_public_test_image=mark_public_test
                )
                st.success(
                    f"Encrypted & stored **{record['filename']}** — "
                    f"Exact seal (`SHA-256`): `{record['sha256'][:16]}...` · "
                    f"Visual ID (`pHash`): `{record['phash64']}`"
                )
            except VaultValidationError as exc:
                st.error(f"{f.name}: {exc}")

    items = list_vault_images(user["id"])
    st.write("")
    step_card(
        "B",
        f"Your Encrypted Vault ({len(items)} stored {'photo' if len(items) == 1 else 'photos'})",
        "Expand any item below to preview the decrypted image in memory, inspect its fingerprints, or "
        "change its sharing permission.",
        badge_html=status_badge(f"Owner: {user['username']}", "neutral"),
    )

    if not items:
        st.info("Your vault is empty right now. Upload a synthetic or test photo above, or head to 3 · Scan to use the seeded demo images.")
        return

    for item in items:
        is_pub = bool(item.get("is_public_test_image"))
        tag_text = "PUBLIC TEST IMAGE" if is_pub else "PRIVATE"
        with st.expander(f"{item['filename']}  ·  [{tag_text}]  ·  {item['uploaded_at'][:19]} UTC", expanded=False):
            col1, col2 = st.columns([1, 2.2])
            with col1:
                raw = get_vault_image_bytes(user["id"], item["image_id"])
                if raw is not None:
                    st.image(raw, caption=item["filename"], width=210)
            with col2:
                badge = (
                    status_badge("test image, safe to share publicly", "warning")
                    if is_pub
                    else status_badge("PRIVATE (reverse-image upload blocked)", "ok")
                )
                st.markdown(f"**Sharing Policy:** {badge}", unsafe_allow_html=True)
                st.write(f"**Vault Image ID:** `{item['image_id']}`")
                st.write(f"**Format & Size:** `{item['mime_format']}` · `{item['size_bytes']:,} bytes` · Uploaded `{item['uploaded_at']}`")

                m1, m2 = st.columns(2)
                with m1:
                    st.text_input(
                        "Exact File Seal (SHA-256)",
                        value=item["sha256"],
                        disabled=True,
                        key=f"sha_view_{item['image_id']}",
                        help="SHA-256: A 64-character cryptographic digest. Even a 1-byte change produces a totally different seal.",
                    )
                with m2:
                    st.text_input(
                        "Visual Fingerprint (64-bit pHash)",
                        value=item["phash64"],
                        disabled=True,
                        key=f"ph_view_{item['image_id']}",
                        help="Perceptual Hash (pHash): Summarizes visual structure in 64 bits so resized, recompressed, or lightly edited copies still score high similarity.",
                    )

                b_col1, b_col2 = st.columns(2)
                with b_col1:
                    toggle_lbl = (
                        "Revoke 'test image, safe to share publicly' mark"
                        if is_pub
                        else "Mark as 'test image, safe to share publicly'"
                    )
                    if st.button(toggle_lbl, key=f"pub_{item['image_id']}"):
                        set_vault_image_public_test_mark(user["id"], item["image_id"], not is_pub)
                        st.rerun()
                with b_col2:
                    if st.button("Delete Image & Vault Record", key=f"del_{item['image_id']}"):
                        if delete_vault_image(user["id"], item["image_id"]):
                            st.success("Image and its encrypted vault record deleted.")
                            st.rerun()


if __name__ == "__main__":
    main()
