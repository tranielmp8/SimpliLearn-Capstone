"""
InsightForge – Healthcare Agent
Agentic healthcare assistant built with LangGraph + Groq.
Provides: patient history retrieval, appointment booking,
doctor availability, and medical information search.
"""

import json
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent


LLM_MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """You are a helpful healthcare assistant for InsightForge Clinic.
You help patients and staff with:
- Retrieving patient medical records and history
- Checking doctor availability by specialty
- Booking appointments
- Searching for medical information and treatment guidelines

Patient IDs are P001 through P004. Always confirm details before booking.
Be concise, professional, and empathetic."""


# ── Mock Data ─────────────────────────────────────────────────────────────────

PATIENT_DB = {
    "P001": {
        "name": "Arjun Mehta",
        "age": 58,
        "gender": "Male",
        "conditions": ["Type 2 Diabetes", "Hypertension"],
        "medications": ["Metformin 500mg", "Amlodipine 5mg"],
        "allergies": ["Penicillin"],
        "history": [
            "Diagnosed Type 2 Diabetes 2018",
            "Blood pressure controlled since 2021",
            "HbA1c 7.2% (Jan 2026)",
            "Annual retinal screening due Jun 2026",
        ],
        "attending_doctor": "Dr. Anita Bose (Endocrinology)",
    },
    "P002": {
        "name": "Sunita Rao",
        "age": 45,
        "gender": "Female",
        "conditions": ["Chronic Kidney Disease Stage 3"],
        "medications": ["Losartan 50mg", "Iron supplements 200mg"],
        "allergies": ["Sulfa drugs"],
        "history": [
            "CKD Stage 3 detected 2022",
            "eGFR 42 mL/min (Feb 2026)",
            "Dietary: low sodium, low potassium",
            "Nephrology follow-up every 3 months",
        ],
        "attending_doctor": "Dr. Kavitha Sharma (Nephrology)",
    },
    "P003": {
        "name": "David Fernandez",
        "age": 67,
        "gender": "Male",
        "conditions": ["Coronary Artery Disease", "Atrial Fibrillation"],
        "medications": ["Warfarin 5mg", "Atorvastatin 40mg", "Metoprolol 25mg"],
        "allergies": ["None"],
        "history": [
            "CABG surgery 2019",
            "Pacemaker implanted 2023",
            "INR 2.4 (Mar 2026) — therapeutic range",
            "Cardiac rehab completed Jan 2026",
        ],
        "attending_doctor": "Dr. Ramesh Iyer (Cardiology)",
    },
    "P004": {
        "name": "Priya Nair",
        "age": 34,
        "gender": "Female",
        "conditions": ["Hypothyroidism", "PCOS"],
        "medications": ["Levothyroxine 50mcg", "Metformin 250mg"],
        "allergies": ["Iodine contrast"],
        "history": [
            "TSH 4.8 mIU/L (Jan 2026) — mildly elevated, dose adjustment pending",
            "PCOS managed with lifestyle changes since 2020",
            "Annual thyroid ultrasound due Aug 2026",
        ],
        "attending_doctor": "Dr. Anita Bose (Endocrinology)",
    },
}

DOCTOR_SCHEDULE = {
    "nephrology": {
        "doctor": "Dr. Kavitha Sharma",
        "available_slots": ["Mon 10:00", "Wed 14:00", "Fri 11:00"],
    },
    "cardiology": {
        "doctor": "Dr. Ramesh Iyer",
        "available_slots": ["Tue 09:00", "Thu 15:00", "Sat 10:00"],
    },
    "endocrinology": {
        "doctor": "Dr. Anita Bose",
        "available_slots": ["Mon 14:00", "Wed 10:00", "Fri 16:00"],
    },
    "general": {
        "doctor": "Dr. Samuel Mathew",
        "available_slots": ["Mon 09:00", "Tue 11:00", "Wed 09:00", "Thu 10:00", "Fri 09:00"],
    },
}

# Mutable in-session booking store
BOOKED_APPOINTMENTS: list[dict] = []


# ── Tools ─────────────────────────────────────────────────────────────────────

@tool
def get_patient_history(patient_id: str) -> str:
    """Retrieve full medical history, conditions, medications, and allergies for a patient.
    Use patient IDs: P001 (Arjun Mehta), P002 (Sunita Rao), P003 (David Fernandez), P004 (Priya Nair)."""
    pid = patient_id.strip().upper()
    if pid not in PATIENT_DB:
        return (
            f"No record found for ID '{patient_id}'. "
            f"Valid IDs: {', '.join(PATIENT_DB.keys())} — "
            f"({', '.join(p['name'] for p in PATIENT_DB.values())})"
        )
    p = PATIENT_DB[pid]
    return (
        f"Patient: {p['name']} (ID: {pid})\n"
        f"Age: {p['age']} | Gender: {p['gender']}\n"
        f"Conditions: {', '.join(p['conditions'])}\n"
        f"Medications: {', '.join(p['medications'])}\n"
        f"Allergies: {', '.join(p['allergies'])}\n"
        f"Attending: {p['attending_doctor']}\n"
        f"History:\n" + "\n".join(f"  • {h}" for h in p["history"])
    )


@tool
def check_doctor_availability(specialty: str) -> str:
    """Check available appointment slots for a medical specialty.
    Valid specialties: nephrology, cardiology, endocrinology, general."""
    key = specialty.strip().lower()
    match = next((k for k in DOCTOR_SCHEDULE if k in key or key in k), None)
    if not match:
        return (
            f"No doctors found for specialty '{specialty}'. "
            f"Available specialties: {', '.join(DOCTOR_SCHEDULE.keys())}"
        )
    info = DOCTOR_SCHEDULE[match]
    slots = info["available_slots"]
    if not slots:
        return f"No slots currently available for {info['doctor']} ({match.title()})."
    return (
        f"Doctor: {info['doctor']} ({match.title()})\n"
        f"Available slots:\n" + "\n".join(f"  • {s}" for s in slots)
    )


@tool
def book_appointment(patient_id: str, specialty: str, slot: str) -> str:
    """Book a medical appointment for a patient.
    Args:
        patient_id: Patient ID (P001–P004)
        specialty: Medical specialty (nephrology, cardiology, endocrinology, general)
        slot: Exact slot string from check_doctor_availability (e.g. 'Mon 10:00')"""
    pid = patient_id.strip().upper()
    if pid not in PATIENT_DB:
        return f"Unknown patient ID '{patient_id}'. Valid IDs: {', '.join(PATIENT_DB.keys())}"

    key = specialty.strip().lower()
    match = next((k for k in DOCTOR_SCHEDULE if k in key or key in k), None)
    if not match:
        return f"Unknown specialty '{specialty}'. Valid: {', '.join(DOCTOR_SCHEDULE.keys())}"

    info = DOCTOR_SCHEDULE[match]
    if slot not in info["available_slots"]:
        available = info["available_slots"]
        if not available:
            return f"No slots available for {info['doctor']}."
        return (
            f"Slot '{slot}' is unavailable for {info['doctor']}. "
            f"Available: {', '.join(available)}"
        )

    info["available_slots"].remove(slot)
    import random
    confirmation_id = f"APT-{random.randint(10000, 99999)}"
    patient_name = PATIENT_DB[pid]["name"]

    BOOKED_APPOINTMENTS.append({
        "confirmation_id": confirmation_id,
        "patient_id": pid,
        "patient_name": patient_name,
        "specialty": match,
        "doctor": info["doctor"],
        "slot": slot,
    })

    return (
        f"Appointment booked successfully!\n"
        f"Confirmation: {confirmation_id}\n"
        f"Patient: {patient_name} ({pid})\n"
        f"Doctor: {info['doctor']} ({match.title()})\n"
        f"Slot: {slot}"
    )


@tool
def search_medical_info(query: str) -> str:
    """Search for up-to-date medical information about a disease, condition, or treatment guidelines.
    Use specific medical terms for best results (e.g. 'chronic kidney disease treatment 2024')."""
    try:
        from langchain_community.tools import DuckDuckGoSearchRun
        search = DuckDuckGoSearchRun()
        results = search.run(f"{query} medical treatment guidelines")
        return results[:1500]
    except Exception as e:
        return (
            f"Medical search unavailable ({type(e).__name__}). "
            f"For '{query}', please consult: MedlinePlus (medlineplus.gov), "
            f"WHO (who.int), or Mayo Clinic (mayoclinic.org)."
        )


@tool
def get_booked_appointments() -> str:
    """Retrieve all appointments currently booked in this session."""
    if not BOOKED_APPOINTMENTS:
        return "No appointments have been booked yet."
    lines = []
    for appt in BOOKED_APPOINTMENTS:
        lines.append(
            f"[{appt['confirmation_id']}] {appt['patient_name']} → "
            f"{appt['doctor']} ({appt['specialty'].title()}) @ {appt['slot']}"
        )
    return "\n".join(lines)


# ── Agent builder ─────────────────────────────────────────────────────────────

def build_healthcare_agent(groq_api_key: str):
    llm = ChatGroq(
        api_key=groq_api_key,
        model_name=LLM_MODEL,
        temperature=0.1,
        max_tokens=1024,
    )
    tools = [
        get_patient_history,
        check_doctor_availability,
        book_appointment,
        search_medical_info,
        get_booked_appointments,
    ]
    return create_react_agent(llm, tools, prompt=SYSTEM_PROMPT)


# ── Agent runner ──────────────────────────────────────────────────────────────

def run_agent(agent, user_message: str, chat_history: list[dict]) -> dict:
    """Invoke the agent and return the answer plus tool trace."""
    lc_messages = []
    for msg in chat_history[-8:]:
        if msg["role"] == "user":
            lc_messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            lc_messages.append(AIMessage(content=msg["content"]))
    lc_messages.append(HumanMessage(content=user_message))

    result = agent.invoke({"messages": lc_messages})
    all_messages = result["messages"]

    # Extract tool trace from ToolMessage objects
    tool_trace = []
    for msg in all_messages:
        if msg.__class__.__name__ == "ToolMessage":
            tool_trace.append({
                "tool": msg.name,
                "output": msg.content[:600],
            })

    # Final answer = last AIMessage with non-empty content
    answer = ""
    for msg in reversed(all_messages):
        if msg.__class__.__name__ == "AIMessage" and msg.content:
            answer = msg.content
            break

    return {"answer": answer, "tool_trace": tool_trace}
