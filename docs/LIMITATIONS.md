# DeepGuard Scope, Safety & Technical Limitations

> [!IMPORTANT]
> DeepGuard is an **educational Parallel and Distributed Computing (PDC) prototype**. Every scan result, perceptual hash similarity score, deepfake classifier score, and metadata indicator is **probabilistic** and requires human review.

---

## 1. Live Search Scope (Not Whole-Internet Indexing)

DeepGuard does **not** crawl, spider, or search the entire internet, commercial search-engine indexes, or authenticated social networks:

1. **Public Licensed Collection — `LIVE (public licensed images)` (`deepguard/sources/live_openverse.py`)**:
   - Searches **only** the public Openverse API (`https://api.openverse.org/v1/images/`) using user-supplied text keywords (`page_size <= 30`).
   - **Privacy boundary**: Only text keywords leave the machine. User vault images, query images, and image hashes are **never** uploaded to Openverse or any third party.
   - **Zero disk persistence**: Thumbnails are fetched into RAM only to compute `SHA-256`, 64-bit `pHash`, and a tiny in-memory preview (`<= 96x96`), along with license and creator attribution; original downloaded bytes are discarded immediately.

2. **Wikimedia Commons Media Archive — `LIVE (Wikimedia Commons)` (`deepguard/sources/live_wikimedia.py`)**:
   - Queries **only** the Wikimedia Commons MediaWiki API (`https://commons.wikimedia.org/w/api.php`, `action=query`, `generator=search` in Namespace `6` / `File:`, `prop=imageinfo` with server-generated thumbnails) using user-supplied text keywords (`<= 30` results) and a Wikimedia-compliant `User-Agent` containing a project URL and contact string.
   - **Privacy & storage boundary**: Only text keywords leave the machine; thumbnails are downloaded into RAM only (`SHA-256`, `pHash`, tiny preview, Commons description URL, and license retained; no originals written to disk).

3. **Consented External Reverse-Image Search — `LIVE (reverse-image search, consented test image)` (`deepguard/sources/reverse_image.py`)**:
   - **OFF by default** across both General Scan and Custom Scan.
   - **Strict privacy & consent gate**: Permitted **only** for images explicitly marked `"test image, safe to share publicly"` accompanied by an explicit scan-time consent checkbox. Vault images lacking the `"test image, safe to share publicly"` mark in the database are **hard-refused**, ensuring private vault photographs are never uploaded to any third-party API.
   - **Audit & credential hygiene**: Provider API keys (`SERPAPI_KEY` or `BING_VISUAL_SEARCH_KEY`) are read strictly from environment variables or `.streamlit/secrets.toml` and are never logged or printed. Upon consent, an audit event (`reverse_image_consent`) records only the `image_id` and `provider` name (never the image). Returned candidate URLs are SSRF-validated and fingerprinted in RAM only (zero originals persisted). If no API key is configured or the provider is unreachable, the source is reported as `inaccessible`.
   - **Provider-index ceiling**: Coverage is strictly limited to public web pages currently indexed by Openverse, Wikimedia Commons, the configured reverse-image provider (Bing Visual Search / SerpApi Google Lens), or the specific authorized URLs entered below — **never the whole internet**, unindexed sites, or private/authenticated platforms.

4. **User-Authorized Web Pages — `LIVE (authorized website)` (`deepguard/sources/authorized_url.py`)**:
   - Scans **only** explicit `http://` or `https://` page URLs entered by the user **after** checking *"I own or am authorized to scan this site"* (unconfirmed requests are blocked and recorded in the hash-chained audit log).
   - **Safety boundaries**:
     - Same-domain `<img src="...">` assets only (cross-domain embeds and redirects are ignored/refused).
     - Strict **SSRF protection**: resolves DNS via `socket.getaddrinfo` on every request and redirect hop, refusing `localhost`, loopback (`127.0.0.0/8`, `::1`), RFC-1918/4193 private networks, link-local/cloud-metadata ranges (`169.254.0.0/16`, `fe80::/10`), CGNAT (`100.64.0.0/10`), multicast/reserved addresses, and `.onion`/`.local` suffixes.
     - Respects site `robots.txt` rules, polite request rate-limiting, timeouts, `Content-Type: image/*`, max `30` images per page, max `5 MB` per image, and a `25 MP` Pillow decompression-bomb ceiling.
     - Keeps no downloaded originals on disk; unreachable or blocked pages are reported separately as `inaccessible`.

---

## 2. Self-Hosted & Simulated Dark Web / Onion Source

DeepGuard **never** crawls, indexes, or connects to real third-party dark-web or `.onion` sites:

- **`SIMULATED Tor resource (self-hosted)` (`onion_lab/start_lab.py` & `crawler/tor_source.py`)**:
  - Starts two local Python HTTP servers bound **strictly to `127.0.0.1`** serving a synthetic folder (`data/dark_web_lab/`) populated from the synthetic `dark_web` Pillow corpus plus one synthetic manipulated query copy (`case5_manipulated.jpg` — no real people).
  - In isolated Linux/Colab lab environments with `tor` installed, `start_lab.py` generates a runtime `torrc` exposing those two `127.0.0.1` servers as self-hosted `.onion` hidden services and writes ONLY those generated hostnames into a git-ignored runtime allowlist (`onion_lab/runtime/allowlist.txt`).
  - `crawler/tor_source.py` routes `.onion` requests exclusively through `socks5h://127.0.0.1:9050` and **hard-refuses any host not present in `allowlist.txt`**, logging every refusal to the audit ledger (`tor_allowlist_refused`).
  - **Local simulation fallback & laptop policy**:
    - Tor is **never** started on the Windows development laptop.
    - Whenever Tor is unavailable or a hidden-service descriptor does not publish within 3 minutes, DeepGuard automatically falls back to the same self-hosted `127.0.0.1` servers and displays the banner:
      > `Tor unavailable, using local simulation`

---

## 3. Perceptual Hashing, Classifier & Forensic Metadata Boundaries

1. **60% Perceptual Hash Threshold**:
   - Qualifying by `similarity >= 60%` (`100 * (1 - HammingDistance / 64)`) is an **educational project screening rule, not an identity match** and not proof of copyright or personal-image misuse.
2. **Deepfake Classifier (`dima806/deepfake_vs_real_image_detection`)**:
   - The `0–100%` deepfake likelihood is a model softmax output (`P(Fake)`), **not** the percentage of manipulated pixels and **not** proof of authenticity or manipulation.
   - See [MODEL_CARD.md](file:///d:/deepSea/docs/MODEL_CARD.md) for full architecture, CuPy RawKernel (CUDA C) preprocessing notes, concept-drift caveats, and why synthetic non-face Pillow images are for pipeline verification rather than face-detection accuracy.
3. **EXIF & File Metadata**:
   - EXIF fields (`Software`, `Model`, `DateTimeOriginal`, `GPSInfo`) are routinely stripped or rewritten by messaging apps, websites, and editors, and **cannot establish uploader identity or physical location**.
   - Raw GPS coordinates are hidden by default (only tag presence is shown unless authorized evidence handling is explicitly toggled on synthetic demo data).
4. **NCCIA Reporting**:
   - All reporting actions in DeepGuard are **strictly `SIMULATED`**. Evidence packages are built locally in memory with SHA-256 manifests for user inspection; DeepGuard never transmits files or reports over the network.
