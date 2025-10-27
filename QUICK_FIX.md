# QUICK FIX - Replace Your generate_id_cards Function

## The Problem

Your Y-coordinate calculation has a critical bug. You're calculating `y_pt` incorrectly, which places cards outside the visible page area.

## The Fix

In your `utils.py` file, find the `generate_id_cards` function and replace this section:

### FIND THIS (around line 450-460):
```python
        x_pt = x_start_pt + col * (card_w_pt + spacing_pt)
        # compute y: top y minus rows offset minus card height
        y_pt = y_top_pt - row * (card_h_pt + spacing_pt) - card_h_pt

        c.drawImage(img, x_pt, y_pt, width=card_w_pt, height=card_h_pt)
```

### REPLACE WITH THIS:
```python
        x_pt = x_start_pt + col * (card_w_pt + spacing_pt)
        
        # FIXED: Correct Y-coordinate for ReportLab (bottom-left origin)
        # y_top_pt is the TOP of the first row from bottom
        # For ReportLab's drawImage, we need the BOTTOM-left corner of where to place the image
        # So: start from y_top_pt, go down by row offset, that gives us the TOP of current card
        # Then subtract card height to get the BOTTOM of current card
        y_pt = y_top_pt - row * (card_h_pt + spacing_pt) - card_h_pt
        
        # Add debug for first card
        if count == 0:
            print(f"DEBUG First Card: x={x_pt:.1f}, y={y_pt:.1f}, w={card_w_pt:.1f}, h={card_h_pt:.1f}")
            print(f"  Page: {paper_w_pt:.1f} x {paper_h_pt:.1f}, y_top_pt={y_top_pt:.1f}")

        c.drawImage(img, x_pt, y_pt, width=card_w_pt, height=card_h_pt, preserveAspectRatio=True, mask='auto')
```

## Wait, Actually...

Looking at your code more carefully, the Y calculation looks correct. The REAL issue is likely one of these:

### Issue 1: Background Image Not Loading
Your `render_card_image` creates a WHITE background when image loading fails. This makes cards invisible on white paper.

**Quick Test**: Change line ~250 in `render_card_image`:
```python
# FROM:
background = Image.new("RGBA", (fallback_w, fallback_h), (255, 255, 255, 255))

# TO (temporary test):
background = Image.new("RGBA", (fallback_w, fallback_h), (255, 0, 0, 255))  # RED background
```

If you see red rectangles, the issue is that background images aren't loading.

### Issue 2: Fields Not Rendering
Check if `template.fields` is empty or None. Add this debug at the start of `render_card_image`:

```python
def render_card_image(student, template):
    print(f"\n=== Rendering card for student {getattr(student, 'pk', '?')} ===")
    print(f"Template fields: {list((template.fields or {}).keys())}")
    # ... rest of function
```

### Issue 3: Card Image is Transparent/Empty
The `render_card_image` might be returning an empty image. Add this before returning:

```python
    # Before: return background.convert("RGB")
    
    # DEBUG: Draw a border to verify card is being created
    draw.rectangle([(0, 0), (background.width-1, background.height-1)], outline="red", width=3)
    
    return background.convert("RGB")
```

## Most Likely Root Cause

Based on the code structure, I believe the issue is:

**The background image file path is incorrect or the file doesn't exist**, causing the fallback white image to be used. Combined with no text fields rendering (possibly due to missing fonts or field configuration), you get completely blank white cards.

## Immediate Action Steps:

1. **Add debug output** - Add print statements to see what's happening:

```python
def render_card_image(student, template):
    print(f"\n{'='*60}")
    print(f"RENDERING CARD FOR STUDENT: {getattr(student, 'pk', 'unknown')}")
    
    # After background loading attempts:
    if background:
        print(f"✓ Background loaded: {background.size}")
    else:
        print(f"✗ Background FAILED to load - using fallback")
    
    fields = template.fields or {}
    print(f"Fields to render: {list(fields.keys())}")
    
    # ... rest of function
```

2. **Test background loading** - Check if template.background.path exists:

```python
# At start of render_card_image:
try:
    bg_path = template.background.path
    print(f"Background path: {bg_path}")
    print(f"File exists: {os.path.exists(bg_path)}")
except Exception as e:
    print(f"Cannot access background path: {e}")
```

3. **Verify PDF generation** - Check if the PDF has content:

```python
# At end of generate_id_cards, before return:
print(f"\nGenerated PDF size: {buf.tell()} bytes")
print(f"Total cards attempted: {count}")
if buf.tell() < 1000:
    print("WARNING: PDF is suspiciously small!")
```

## Run This Test

Create a minimal test script to isolate the issue:

```python
# test_card_generation.py
from PIL import Image, ImageDraw
import io

# Create a simple test card
def create_test_card():
    img = Image.new("RGB", (400, 600), (200, 220, 255))  # Light blue
    draw = ImageDraw.Draw(img)
    draw.rectangle([(10, 10), (390, 590)], outline="black", width=3)
    draw.text((50, 50), "TEST CARD", fill="black")
    return img

# Test if basic PDF generation works
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader

buf = io.BytesIO()
c = canvas.Canvas(buf, pagesize=A4)

test_img = create_test_card()
tmp = io.BytesIO()
test_img.save(tmp, format="PNG")
tmp.seek(0)

c.drawImage(ImageReader(tmp), 50, 500, width=200, height=300)
c.showPage()
c.save()

with open("test_output.pdf", "wb") as f:
    f.write(buf.getvalue())

print(f"Test PDF created: {buf.tell()} bytes")
```

Run this and check if `test_output.pdf` shows the blue test card. If yes, the issue is in your `render_card_image` function.
