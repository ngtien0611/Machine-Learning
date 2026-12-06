from PIL import Image, ImageOps, ImageDraw
from pathlib import Path
root=Path(r"C:\Users\AD\Downloads\DA_HOCMAY\reports\_weather_report_render")
files=sorted(root.glob("page-*.png"), key=lambda p:int(p.stem.split('-')[1]))
for start in range(0,len(files),4):
    thumbs=[]
    for p in files[start:start+4]:
        im=Image.open(p).convert("RGB")
        im.thumbnail((430,610))
        tile=Image.new("RGB",(450,650),"#d8e0e8")
        tile.paste(im,((450-im.width)//2,28))
        ImageDraw.Draw(tile).text((12,7),p.stem,fill="#142d45")
        thumbs.append(tile)
    sheet=Image.new("RGB",(900,1300),"white")
    for i,im in enumerate(thumbs): sheet.paste(im,((i%2)*450,(i//2)*650))
    sheet.save(root/f"contact-{start//4+1}.png")
