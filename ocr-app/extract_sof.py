import os
import fitz  # PyMuPDF
import easyocr
import json
from transformers import pipeline

# ----------------------------
# PDF to Images
# ----------------------------
def pdf_to_images(pdf_path, output_folder="pdf_images"):
    """Convert PDF pages to images and return list of file paths."""
    os.makedirs(output_folder, exist_ok=True)
    doc = fitz.open(pdf_path)
    image_paths = []
    for i, page in enumerate(doc):
        pix = page.get_pixmap()
        image_path = os.path.join(output_folder, f"page_{i+1}.png")
        pix.save(image_path)
        image_paths.append(image_path)
    return image_paths


# ----------------------------
# OCR Extraction
# ----------------------------
def ocr_images(image_paths):
    """Extract text from images using EasyOCR."""
    reader = easyocr.Reader(["en"], gpu=False)
    text = ""
    for img_path in image_paths:
        result = reader.readtext(img_path, detail=0)
        text += "\n".join(result) + "\n"
    return text


# ----------------------------
# LLaMA Extraction
# ----------------------------
def extract_sof_info(sof_text, llm):
    schema = {
        "Vessel_Details": {
            "Vessel_Name": "",
            "IMO_Number": "",
            "Official_Number": "",
            "Year_Built": "",
            "DWT": "",
            "GRT": "",
            "NRT": "",
            "LOA": "",
            "Beam": "",
            "Depth": "",
            "Master_Name": "",
            "Owners": "",
            "Charterers": "",
            "Agents": ""
        },
        "Ports": {
            "Port_Name": "",
            "Allocated_Berth_Pier": "",
            "Port_of_Loading": "",
            "Port_of_Discharging": "",
            "Next_Port": "",
            "ETA_Next_Port": ""
        },
        "Cargo_Details": {
            "Cargo_Description": "",
            "Shipper": "",
            "Consignee": "",
            "Quantity_Bill_of_Lading": "",
            "Quantity_Outturn": "",
            "Quantity_Loaded": "",
            "Quantity_Discharged": ""
        },
        "Times_Events": {
            "Vessel_Arrived_Roads": "",
            "Pilot_On_Board_Arrival": "",
            "Notice_of_Readiness_Tendered": "",
            "Notice_of_Readiness_Accepted": "",
            "First_Line_Ashore": "",
            "All_Fast": "",
            "Free_Pratique_Granted": "",
            "Commenced_Loading": "",
            "Completed_Loading": "",
            "Commenced_Discharging": "",
            "Completed_Discharging": "",
            "Documents_On_Board": "",
            "Pilot_On_Board_Sailing": "",
            "Vessel_Sailed": ""
        },
        "Draft_Survey": {
            "Draft_FWD_Arrival": "",
            "Draft_AFT_Arrival": "",
            "Draft_FWD_Departure": "",
            "Draft_AFT_Departure": ""
        },
        "Consumables": {
            "Fuel_Oil_Arrival": "",
            "Fuel_Oil_Departure": "",
            "Gas_Oil_Arrival": "",
            "Gas_Oil_Departure": "",
            "Fresh_Water_Arrival": "",
            "Fresh_Water_Departure": ""
        },
        "Working_Hours": {
            "Shift_1": "",
            "Shift_2": "",
            "Shift_3": "",
            "Meal_Breaks": ""
        },
        "Signatures": {
            "Agent_Sign": "",
            "Master_Sign": "",
            "Stamp": ""
        },
        "General_Remarks": ""
    }

    prompt = f"""
    You are an information extraction AI. 
    Extract SOF details from the following text and fill in the schema.
    Return valid JSON only, matching this schema strictly:
    {json.dumps(schema, indent=2)}

    SOF TEXT:
    {sof_text}
    """

    response = llm(prompt, max_new_tokens=2048)
    text_out = response[0]["generated_text"]

    # Try to locate JSON in the output
    try:
        start = text_out.index("{")
        end = text_out.rindex("}") + 1
        json_str = text_out[start:end]
        parsed = json.loads(json_str)
    except Exception as e:
        print("❌ Could not parse JSON:", e)
        parsed = {"error": "Failed to parse model output", "raw_output": text_out}

    return parsed


# ----------------------------
# Main Runner
# ----------------------------
if __name__ == "__main__":
    pdf_path = r"C:\Users\hp\Desktop\sof-event-extracter\.venv\data\(5) MV Ernest Vinberg.pdf"

    print("📄 Converting PDF to images...")
    image_paths = pdf_to_images(pdf_path)

    print("🔍 Extracting text with OCR...")
    sof_text = ocr_images(image_paths)

    print("🤖 Loading LLaMA model...")
    llm = pipeline(
        "text-generation",
        model="mistralai/Mistral-7B-Instruct-v0.2", 
        device_map="auto"
    )


    print("📊 Extracting structured info...")
    result = extract_sof_info(sof_text, llm)

    print("\n✅ Extracted Information:")
    print(json.dumps(result, indent=4))
