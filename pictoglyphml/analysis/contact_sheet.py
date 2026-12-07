from pathlib import Path
from textwrap import wrap

from PIL import Image, ImageDraw

SIZE = (620, 500)


def box_coordinates(row):
    try:
        return tuple(int(row[key]) for key in ('x', 'y', 'width', 'height'))
    except (KeyError, TypeError, ValueError):
        return None


def annotate(row, title, colour):
    panel = Image.new('RGB', SIZE, '#f4f4f4')
    draw = ImageDraw.Draw(panel)
    draw.text((12, 10), title, fill=colour)
    coords = box_coordinates(row)
    lines = [f"ID: {row.get('crop_id', '')}", f"Box (x, y, w, h): {coords}"]
    try:
        with Image.open(row['source_image_path']) as original:
            width, height = original.size
            preview = original.copy()
            preview.thumbnail((596, 300))
            preview = preview.convert('RGB')
        left, top = (SIZE[0] - preview.width) // 2, 36
        panel.paste(preview, (left, top))
        draw.rectangle((left, top, left + preview.width - 1, top + preview.height - 1), outline='#777777')
        lines.append(f'Source: {width} x {height} px (raw pixel orientation)')
        if coords is not None:
            x, y, w, h = coords
            if w > 0 and h > 0:
                x1, y1, x2, y2 = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
                if x1 < x2 and y1 < y2:
                    sx, sy = preview.width / width, preview.height / height
                    bounds = (left + x1 * sx, top + y1 * sy, left + x2 * sx, top + y2 * sy)
                    draw.rectangle(bounds, outline=colour, width=3)
                    if (x1, y1, x2, y2) != (x, y, x + w, y + h):
                        lines.append('Box clipped for display only; extends outside image.')
                else:
                    lines.append('Box lies entirely outside the image.')
            else:
                lines.append('Invalid box size; no rectangle drawn.')
        else:
            lines.append('Invalid coordinates; no rectangle drawn.')
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        draw.text((12, 150), 'Source image unavailable or unreadable', fill=colour)
        lines.append(f'Preview error: {type(error).__name__}: {error}')
    lines.extend([f"File: {Path(row['source_image_path']).name}", row.get('error', '')])
    y = 345
    for line in lines:
        for segment in wrap(str(line), width=91) or ['']:
            if y > 475:
                draw.text((12, 482), 'Full details in CSV', fill='#555555')
                return panel
            draw.text((12, y), segment, fill='#222222')
            y += 15
    return panel


def comparison_panel(failure, success, basis):
    failed = annotate(failure, 'FAILED EXTRACTION', '#b91c1c')
    if success:
        passed = annotate(success, f'SUCCESS: {basis}', '#166534')
    else:
        passed = Image.new('RGB', SIZE, '#f4f4f4')
        ImageDraw.Draw(passed).text((12, 10), 'No comparable successful crop in manifest', fill='#555555')
    pair = Image.new('RGB', (SIZE[0] * 2, SIZE[1]), 'white')
    pair.paste(failed, (0, 0))
    pair.paste(passed, (SIZE[0], 0))
    return pair


def save_sheets(pairs, output, per_page=4):
    paths = []
    for index in range(0, len(pairs), per_page):
        batch = pairs[index:index + per_page]
        sheet = Image.new('RGB', (SIZE[0] * 2, SIZE[1] * len(batch)), 'white')
        for offset, path in enumerate(batch):
            with Image.open(path) as panel:
                sheet.paste(panel, (0, offset * SIZE[1]))
        destination = output / f'contact_sheet_{index // per_page + 1:03d}.png'
        sheet.save(destination)
        paths.append(destination.name)
    return paths
