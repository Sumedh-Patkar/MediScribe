SPEAKER_ROLES = {"A": "Doctor", "B": "Patient"}


def build_transcript(turns: list) -> str:
    lines = []
    for turn in turns:
        if not turn.get("end_of_turn"):
            continue
        label = turn.get("speaker_label", "?")
        role = SPEAKER_ROLES.get(label, "Patient")
        text = turn.get("transcript", "").strip()
        if text:
            lines.append(f"{role}: {text}")
    return "\n".join(lines)


_SCHEMA = (
    "Return ONLY a valid JSON object — no markdown, no explanation, no code fences.\n\n"
    "Schema:\n"
    "{\n"
    '  "reason_for_visit": "string or null",\n'
    '  "symptoms": ["string", ...],\n'
    '  "clinical_observations": ["string", ...],\n'
    '  "diagnosis": ["string", ...],\n'
    '  "treatment_plan": ["string", ...],\n'
    '  "needs_review": [\n'
    '    { "item": "string", "section": "symptoms|diagnosis|treatment|other", "reason": "string" }\n'
    "  ]\n"
    "}\n\n"
    "Rules:\n"
    "- Only include information explicitly stated in the transcript. Never invent.\n"
    "- needs_review must flag: ambiguous medication dosages, unresolved symptoms, "
    "possible drug interactions, patient-mentioned allergies not addressed, "
    "conflicting statements, anything requiring doctor verification.\n"
    "- treatment_plan entries must include dosage and duration when mentioned "
    "(e.g. 'Amoxicillin 500mg 3x/day for 7 days').\n"
    "- Keep each item to one concise line."
)


def build_prompt(transcript: str, final: bool = False) -> dict:
    if final:
        system = (
            "You are a clinical documentation AI producing the DEFINITIVE SOAP note "
            "for a completed doctor-patient consultation. The conversation has ended — "
            "extract every clinical detail that was discussed. Be thorough and complete.\n\n"
            + _SCHEMA
            + "\n- For the final note: populate every section as fully as the transcript allows. "
            "Use null for reason_for_visit only if truly absent."
        )
    else:
        system = (
            "You are a clinical documentation AI. Analyze this in-progress doctor-patient "
            "conversation and extract what has been established so far.\n\n"
            + _SCHEMA
            + "\n- Use [] for sections with no data yet. Use null for reason_for_visit if unknown."
        )

    return {
        "model": "claude-sonnet-4-6",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Transcript:\n\n{transcript}"},
        ],
        "max_tokens": 1500,
    }
