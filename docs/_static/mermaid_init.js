document.addEventListener("DOMContentLoaded", function () {
  if (typeof mermaid !== "undefined") {
    mermaid.initialize({
      startOnLoad: false,
      theme: "base",
      flowchart: {
        curve: "basis",
        htmlLabels: true,
        padding: 14,
        nodeSpacing: 36,
        rankSpacing: 42,
        useMaxWidth: true
      },
      themeVariables: {
        primaryColor: "#fdf6ec",
        primaryTextColor: "#332e31",
        primaryBorderColor: "#a55a27",
        lineColor: "#70605c",
        secondaryColor: "#f5ebe0",
        tertiaryColor: "#fffaf5",
        clusterBkg: "#faf6f2",
        clusterBorder: "#c4b5af",
        edgeLabelBackground: "#ffffff",
        fontFamily: "Lato, Helvetica, Arial, sans-serif",
        fontSize: "14px"
      }
    });
    // Node sizes are measured from the text, so draw only once the web font has loaded
    document.fonts.load('14px "Lato"').finally(function () { mermaid.run(); });
  }
});
