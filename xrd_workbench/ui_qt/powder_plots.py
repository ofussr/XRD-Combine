"""Common theme and alignment for fitted and imported powder profiles."""


def style_profile(palette, graph, diff=None):
    paper = palette.base().color()
    ink = palette.text().color()
    graph.addLegend(offset=(-8, 8), brush=paper, labelTextColor=ink)
    graph.showGrid(x=True, y=True, alpha=.12)
    for plot in (graph, diff):
        if plot is None:
            continue
        plot.setBackground(paper)
        for name in ("left", "bottom"):
            axis = plot.getAxis(name)
            axis.setPen(ink)
            axis.setTextPen(ink)
        plot.getAxis("left").setWidth(85)
    if diff is not None:
        diff.setXLink(graph)
