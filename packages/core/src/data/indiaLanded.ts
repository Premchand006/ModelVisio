// India landed-cost defaults (plan C7). These are starting points the user
// can edit on the Decide screen, not a customs ruling: the rate for a real
// shipment depends on the 8-digit HS code the importer declares.
//
// Edge AI boards, accelerator modules and single-board computers are usually
// declared under heading 8471 (data-processing machines) or 8473 (their
// parts). Both are Information Technology Agreement lines with 0% basic
// customs duty; IGST on import is 18%. Power supplies (8504), cameras and
// monitors (8525/8528) can carry 10–20% basic duty plus surcharges.

export interface LandedDefaults {
  /** Basic customs duty, percent. */
  dutyPct: number;
  /** IGST / GST on the duty-paid value, percent. */
  taxPct: number;
  /** Where the rates were read. */
  sources: { label: string; url: string }[];
  /** ISO date the rates were checked. */
  checked: string;
  note: string;
}

export const INDIA_LANDED: LandedDefaults = {
  dutyPct: 0,
  taxPct: 18,
  sources: [
    { label: "HS 8471 rates", url: "https://eximguru.com/indian-customs-duty/8471-automatic-data-processing-machines-and.aspx" },
    { label: "HS 8473 rates", url: "https://eximguru.com/indian-customs-duty/8473-parts-and-accessories-other-than.aspx" },
  ],
  checked: "2026-12-23",
  note: "0% basic customs duty for heading 8471/8473 hardware (IT Agreement lines) and 18% IGST. Defaults you can edit: power supplies, cameras and some modules are declared under other headings with 10–20% duty, so check your HS code.",
};
