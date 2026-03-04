from fastapi import APIRouter, HTTPException

from app.config import ALL_LABELS

router = APIRouter(prefix="/signs", tags=["signs"])

_SIGN_DATA: dict[str, dict] = {
    "A": {"emoji": "🤜", "description": "Make a fist with thumb resting on the side of the index finger.", "category": "alphabet"},
    "B": {"emoji": "🖐",  "description": "Hold four fingers straight up together, thumb tucked across palm.", "category": "alphabet"},
    "C": {"emoji": "🌙", "description": "Curve all fingers and thumb into a C shape.", "category": "alphabet"},
    "D": {"emoji": "👆", "description": "Index finger points up; other fingers and thumb form an O.", "category": "alphabet"},
    "E": {"emoji": "✋", "description": "Curl all four fingers so tips touch thumb. Fingers bent down.", "category": "alphabet"},
    "F": {"emoji": "👌", "description": "Index finger and thumb touch forming a circle; other fingers extend up.", "category": "alphabet"},
    "G": {"emoji": "👉", "description": "Index finger points sideways, thumb points out parallel to index.", "category": "alphabet"},
    "H": {"emoji": "✌️", "description": "Index and middle finger extended horizontally pointing sideways.", "category": "alphabet"},
    "I": {"emoji": "🤙", "description": "Pinky finger extended, all others curled into fist.", "category": "alphabet"},
    "J": {"emoji": "🤙", "description": "Pinky up, draw a J shape in the air.", "category": "alphabet"},
    "K": {"emoji": "✌️", "description": "Index and middle fingers up and spread; thumb between them.", "category": "alphabet"},
    "L": {"emoji": "🤙", "description": "Index finger points up, thumb points out — forming an L shape.", "category": "alphabet"},
    "M": {"emoji": "✊", "description": "Three fingers tucked over thumb, pinky folded down.", "category": "alphabet"},
    "N": {"emoji": "✊", "description": "Two fingers tucked over thumb, others folded down.", "category": "alphabet"},
    "O": {"emoji": "👌", "description": "All fingers and thumb curved together to form an O shape.", "category": "alphabet"},
    "P": {"emoji": "👇", "description": "Middle finger points down, index and thumb form a K shape rotated down.", "category": "alphabet"},
    "Q": {"emoji": "👇", "description": "Index and thumb pointing down, other fingers curled.", "category": "alphabet"},
    "R": {"emoji": "🤞", "description": "Index and middle fingers crossed.", "category": "alphabet"},
    "S": {"emoji": "✊", "description": "Fist with thumb over all four fingers.", "category": "alphabet"},
    "T": {"emoji": "✊", "description": "Fist with thumb tucked between index and middle finger.", "category": "alphabet"},
    "U": {"emoji": "✌️", "description": "Index and middle fingers extended and held together pointing up.", "category": "alphabet"},
    "V": {"emoji": "✌️", "description": "Index and middle fingers spread into a V/peace sign.", "category": "alphabet"},
    "W": {"emoji": "🖖",  "description": "Index, middle, and ring fingers spread out, thumb and pinky curled.", "category": "alphabet"},
    "X": {"emoji": "☝️", "description": "Index finger bent (hooked) like a hook.", "category": "alphabet"},
    "Y": {"emoji": "🤙", "description": "Thumb and pinky extended, other fingers curled — shaka/hang-loose sign.", "category": "alphabet"},
    "Z": {"emoji": "☝️", "description": "Index finger traces a Z shape in the air.", "category": "alphabet"},
    "0": {"emoji": "🅾️", "description": "All fingers and thumb form a round O shape.", "category": "number"},
    "1": {"emoji": "☝️", "description": "Index finger extended upward, all others curled.", "category": "number"},
    "2": {"emoji": "✌️", "description": "Index and middle fingers extended in a V/peace sign.", "category": "number"},
    "3": {"emoji": "🤟", "description": "Thumb, index, and middle fingers extended.", "category": "number"},
    "4": {"emoji": "🖖",  "description": "Four fingers extended and spread, thumb curled across palm.", "category": "number"},
    "5": {"emoji": "🖐",  "description": "All five fingers extended and spread open.", "category": "number"},
    "6": {"emoji": "🤙", "description": "Pinky and thumb touch; other three fingers extended up.", "category": "number"},
    "7": {"emoji": "✋", "description": "Ring finger and thumb touch; other three fingers extended.", "category": "number"},
    "8": {"emoji": "✋", "description": "Middle finger and thumb touch; other fingers extended.", "category": "number"},
    "9": {"emoji": "👌", "description": "Index finger and thumb form a circle; other fingers up.", "category": "number"},
    "Hello":    {"emoji": "👋",  "description": "Open hand at forehead, then move outward — like a salute or wave.", "category": "word"},
    "ThankYou": {"emoji": "🙏",  "description": "Flat hand touches chin, then moves forward and down toward the person.", "category": "word"},
    "Please":   {"emoji": "🤲", "description": "Flat hand rubs circular motion on chest.", "category": "word"},
    "Sorry":    {"emoji": "😔", "description": "Fist makes circular motion on chest.", "category": "word"},
    "Yes":      {"emoji": "✅", "description": "Fist nods up and down (like a head nodding yes).", "category": "word"},
    "No":       {"emoji": "❌", "description": "Index and middle fingers snap closed against thumb.", "category": "word"},
    "ILoveYou": {"emoji": "🤟", "description": "Pinky, index finger, and thumb extended — combines I, L, Y.", "category": "word"},
    "Good":     {"emoji": "👍", "description": "Flat hand at mouth moves forward and lands on the other flat hand.", "category": "word"},
    "Bad":      {"emoji": "👎", "description": "Flat hand at mouth flips downward.", "category": "word"},
    "Help":     {"emoji": "🆘", "description": "Thumbs-up hand lifts on top of flat palm — one hand boosting the other.", "category": "word"},
    "More":     {"emoji": "➕", "description": "Fingertips of both hands tap together repeatedly.", "category": "word"},
    "Stop":     {"emoji": "🛑", "description": "One flat hand chops down onto the other flat palm.", "category": "word"},
    "Eat":      {"emoji": "🍽️", "description": "Fingertips of dominant hand tap mouth repeatedly.", "category": "word"},
    "Drink":    {"emoji": "🥤", "description": "C-shaped hand tilts up toward mouth as if drinking from a cup.", "category": "word"},
    "Where":    {"emoji": "❓", "description": "Index finger shakes back and forth.", "category": "word"},
}


@router.get("")
async def list_signs():
    return {
        "total": len(ALL_LABELS),
        "signs": [
            {
                "label":    label,
                "emoji":    _SIGN_DATA.get(label, {}).get("emoji", "🤚"),
                "category": _SIGN_DATA.get(label, {}).get("category", "unknown"),
            }
            for label in ALL_LABELS
        ],
    }


@router.get("/{label}")
async def get_sign(label: str):
    if label not in ALL_LABELS:
        raise HTTPException(status_code=404, detail=f"Sign '{label}' not supported.")
    data = _SIGN_DATA.get(label, {})
    return {
        "label":       label,
        "emoji":       data.get("emoji", "🤚"),
        "description": data.get("description", "No description available."),
        "category":    data.get("category", "unknown"),
    }
