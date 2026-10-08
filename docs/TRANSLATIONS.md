# UI strings and translation review

## Adding UI strings or a UI language

**New strings** go into `llm-frontend/src/locales/en.json`, `lo.json` and `th.json` (draft Lao and
Thai), then:

```bat
cd llm-frontend
pnpm i18n:meta    :: adds context and priority entries for the new keys; adjust them by hand
pnpm i18n:check   :: fails if a key, placeholder, context or priority entry is missing
```

**A new language**:
1. Add `llm-frontend/src/locales/<code>.json` with the same keys as `en.json`.
2. Add the code to `LANGUAGES` and `resources` in `llm-frontend/src/i18n.ts`, and to `TARGETS` in
   `llm-frontend/scripts/i18n-lib.mjs`.
3. Allow the code in `CHOICES["ui.language"]` in `llm-backend/app/routers/settings.py`.
4. Run `pnpm i18n:check`.

## Translation review

Lao and Thai strings start as AI drafts. Settings shows "Draft translation" for a language until
every P1 string (main navigation, primary buttons, chat screen, errors) has been reviewed.

Files in `llm-frontend/src/locales/`:
- `context.en.json`: where each string appears, what kind of element it is, and a length hint.
  `i18n:check` warns when a translation is longer than 1.3 × the hint.
- `priority.json`: P1 (main screens), P2 (settings and dialogs), P3 (rarely seen).
- `glossary.json`: key terms with their Lao and Thai form and a mode. `translate` means a local
  word, `transliterate` means the English sound in local script, and `keep` means the English
  word as is (common for technical terms).
- `review-state.json`: what was reviewed, when, and a hash of the English text. A changed English
  text makes the string come back for review.

Workflow:

```bat
cd llm-frontend
pnpm i18n:review-export              :: writes TRANSLATION_REVIEW.lo.md and TRANSLATION_REVIEW.th.md
:: open the files, fill in Status (and Correct translation for FIX)
pnpm i18n:review-apply --dry-run     :: check without writing
pnpm i18n:review-apply               :: apply; prints OK/FIX/UNSURE/unreviewed per priority
pnpm build                           :: so the app picks up the new translations and badge
```

The export contains the glossary first, then only strings that are not reviewed yet, are
`UNSURE`, or whose English changed since review, sorted P1 → P3. One example row per status:

| Priority | Key | Context | English | Current translation | Status | Correct translation | Notes |
|---|---|---|---|---|---|---|---|
| P1 | nav.chat | Left icon rail · button · max 20 | Chat | ແຊັດ | OK |  |  |
| P1 | composer.send | Chat page, message box · button · max 20 | Send | ສົ່ງ | FIX | ສົ່ງຂໍ້ຄວາມ |  |
| P2 | settings.theme | Settings page · button · max 20 | Theme | ທີມ | UNSURE |  | ທີມ or ຮູບແບບ? |
| P2 | settings.title | Settings page · heading · max 40 | Settings | ການຕັ້ງຄ່າ |  |  |  |

- `OK`: correct as it is.
- `FIX`: replaced by the correction. The correction must keep every `{{placeholder}}` exactly.
- `UNSURE`: recorded, and the row comes back in the next export with its notes.
- empty: not reviewed.

The apply step changes nothing when any row is wrong. That includes a status other than these
four, a `FIX` without a correction, a correction with different placeholders, and an unknown or
duplicated key. It lists every problem with its line number.
