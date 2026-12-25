/** @type {import("stylelint").Config} */
export default {
  extends: ["stylelint-config-standard"],
  plugins: ["stylelint-order", "stylelint-declaration-strict-value"],
  rules: {
    "order/properties-alphabetical-order": true,
    "scale-unlimited/declaration-strict-value": [
      ["/color$/", "fill", "stroke", "background", "z-index", "font-family"],
      { ignoreFunctions: false, ignoreValues: ["currentcolor", "inherit", "transparent", "none", "initial", "unset"] },
    ],
  },
};
