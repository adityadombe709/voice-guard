"""Helpers that emit WordprocessingML using the paper template's own styles
(BodyText, Heading1/2, tablehead, tablecolhead, tablecopy, tablefootnote, figurecaption, equation)."""
from xml.sax.saxutils import escape


def run(text, italic=False, bold=False, sub=False, sup=False):
    rpr = ""
    if italic or bold or sub or sup:
        rpr = "<w:rPr>" + ("<w:b/><w:bCs/>" if bold else "") + ("<w:i/><w:iCs/>" if italic else "") + \
              ('<w:vertAlign w:val="subscript"/>' if sub else "") + ('<w:vertAlign w:val="superscript"/>' if sup else "") + "</w:rPr>"
    return f'<w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def rich(text):
    """Mini-markup: *italic*, _{sub}, ^{sup}."""
    out, i, buf = [], 0, ""
    while i < len(text):
        c = text[i]
        if c == "*":
            j = text.index("*", i + 1)
            if buf:
                out.append(run(buf)); buf = ""
            out.append(run(text[i + 1:j], italic=True)); i = j + 1
        elif text.startswith("_{", i) or text.startswith("^{", i):
            j = text.index("}", i)
            if buf:
                out.append(run(buf)); buf = ""
            out.append(run(text[i + 2:j], sub=c == "_", sup=c == "^")); i = j + 1
        else:
            buf += c; i += 1
    if buf:
        out.append(run(buf))
    return "".join(out)


def para(text, style="BodyText", lead=None, keep_next=False, jc=None):
    """Body paragraph; `lead` is an italic run-in heading such as 'Experimental setup.'"""
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/>' + ("<w:keepNext/>" if keep_next else "") + \
          (f'<w:jc w:val="{jc}"/>' if jc else "") + "</w:pPr>"
    body = (run(lead, italic=True) + run(" ") if lead else "") + rich(text)
    return f"<w:p>{ppr}{body}</w:p>"


def heading(text, level=1):
    return f'<w:p><w:pPr><w:pStyle w:val="Heading{level}"/></w:pPr>{run(text)}</w:p>'


def equation(expr, num):
    tabs = ('<w:tabs><w:tab w:val="clear" w:pos="720"/><w:tab w:val="center" w:pos="2436" w:leader="none"/>'
            '<w:tab w:val="right" w:pos="4860" w:leader="none"/></w:tabs>')
    F = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'
    body = rich(expr).replace("<w:r><w:rPr>", f"<w:r><w:rPr>{F}<w:i/><w:iCs/>") \
                     .replace("<w:r><w:t ", f"<w:r><w:rPr>{F}<w:i/><w:iCs/></w:rPr><w:t ")
    return (f'<w:p><w:pPr><w:pStyle w:val="equation"/>{tabs}</w:pPr><w:r><w:rPr>{F}</w:rPr><w:tab/></w:r>{body}'
            f'<w:r><w:rPr>{F}</w:rPr><w:tab/><w:t>({num})</w:t></w:r></w:p>')


def table(title, headers, rows, widths, footnote=None, left_first=True):
    tw = sum(widths)
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    b = '<w:{0} w:val="single" w:sz="2" w:space="0" w:color="auto"/>'
    borders = "".join(b.format(x) for x in ("top", "left", "bottom", "right", "insideH", "insideV"))
    tpr = (f'<w:tblPr><w:tblW w:w="{tw}" w:type="dxa"/><w:jc w:val="center"/><w:tblBorders>{borders}</w:tblBorders>'
           '<w:tblLayout w:type="fixed"/><w:tblCellMar><w:top w:w="0" w:type="dxa"/><w:left w:w="72" w:type="dxa"/>'
           '<w:bottom w:w="0" w:type="dxa"/><w:right w:w="72" w:type="dxa"/></w:tblCellMar><w:tblLook w:val="0000"/></w:tblPr>')

    def cell(txt, w, head, j):
        st = "tablecolhead" if head else "tablecopy"
        jc = "" if head else f'<w:jc w:val="{"left" if (j == 0 and left_first) else "center"}"/>'
        r = run(str(txt), bold=True) if head else rich(str(txt))
        return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
                f'<w:p><w:pPr><w:pStyle w:val="{st}"/><w:keepNext/>{jc}</w:pPr>{r}</w:p></w:tc>')

    def tr(cells, head=False):
        trpr = '<w:trPr><w:cantSplit/>' + ("<w:tblHeader/>" if head else "") + '<w:jc w:val="center"/></w:trPr>'
        return "<w:tr>" + trpr + "".join(cell(c, w, head, j) for j, (c, w) in enumerate(zip(cells, widths))) + "</w:tr>"

    xml = f'<w:p><w:pPr><w:pStyle w:val="tablehead"/><w:keepNext/></w:pPr>{run(title)}</w:p>'
    xml += f"<w:tbl>{tpr}<w:tblGrid>{grid}</w:tblGrid>" + tr(headers, True) + "".join(tr(r) for r in rows) + "</w:tbl>"
    if footnote:
        xml += ('<w:p><w:pPr><w:pStyle w:val="tablefootnote"/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="0"/></w:numPr>'
                f'<w:ind w:left="0" w:firstLine="0"/><w:jc w:val="both"/></w:pPr>{rich(footnote)}</w:p>')
    return xml


def figure(rid, docpr_id, name, cx_emu, cy_emu, caption, alt):
    pic = (f'<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr>'
           f'<pic:cNvPr id="{docpr_id}" name="{name}" descr="{escape(alt)}"/><pic:cNvPicPr><a:picLocks noChangeAspect="1" noChangeArrowheads="1"/>'
           f'</pic:cNvPicPr></pic:nvPicPr><pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
           f'<pic:spPr bwMode="auto"><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx_emu}" cy="{cy_emu}"/></a:xfrm>'
           '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>')
    drawing = (f'<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx_emu}" cy="{cy_emu}"/>'
               f'<wp:effectExtent l="0" t="0" r="0" b="0"/><wp:docPr id="{docpr_id}" name="{name}" descr="{escape(alt)}"/>'
               '<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/>'
               '</wp:cNvGraphicFramePr><a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
               f'<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">{pic}</a:graphicData></a:graphic>'
               '</wp:inline></w:drawing>')
    return (f'<w:p><w:pPr><w:pStyle w:val="Normal"/><w:keepNext/><w:spacing w:before="60" w:after="60"/><w:jc w:val="center"/></w:pPr>'
            f'<w:r>{drawing}</w:r></w:p>'
            f'<w:p><w:pPr><w:pStyle w:val="figurecaption"/></w:pPr>{run(caption)}</w:p>')
