# Event label rubric E3

E3 is E2 (`RUBRIC_E2.md`) with 10 more labels. It was frozen on 2026-11-01, after all 800 E2 releases were labelled. The
packets, the output and rules 1 to 14 are E2's.

## What changed

- 10 labels were added to `config/event_labels.csv`. Each is a name the E2 teacher gave under `missing` in at least 4 of
  its 800 releases. `E2_TO_E3` reads those names as the new labels.
- Every labelled release is rechecked for the new labels (`recheck`, then `amend`), so a release labelled before E3 is
  not a false negative for them. A rechecked release takes its E3 labels from the recheck alone, replacing those
  read from its missing names, since the E2 teacher used some names more loosely than rules 15 to 24. The recheck
  changes no E1 or E2 label.

## Added rules

15. CEO search started (`ceo_search`) is the issuer's board starting or running the search for a new CEO without naming
    one. It goes with the CEO label for the departure. A search for another executive takes that executive's label
    (`cfo_change`, `executive_leaves`). A subsidiary's search is `subsidiary_management_change`.
16. Company makes takeover offer (`tender_offer_made`) is the issuer, or a company it owns, making, extending, raising or
    reporting the result of a public tender or exchange offer for another company's shares. When the issuer is the
    target, the label stays `takeover_offer`. An offer for the issuer's own bonds is `bond_buyback`.
17. Divestment planned (`divestment_planned`) is the issuer intending to sell, or running a sales process for, a
    business, subsidiary or asset, with no signed agreement. A signed sale is `divestment_agreed`. Evaluating
    alternatives with no decision to sell, or a review of the whole company, is `strategic_review`.
18. Prospectus published (`prospectus_published`) is a prospectus, listing prospectus, tender offer document or a
    supplement to one being approved or published. The offer itself keeps its own label.
19. Debt converted to shares (`debt_to_equity`) is creditors' claims becoming new shares: restructuring debt converted,
    a loan set off against a share subscription, creditors converting notes. A directed issue paid by setting off debt
    takes `directed_share_issue` too. Issuing a convertible bond is `convertible_bond`.
20. Deal closing delayed (`deal_delayed`) is the expected completion of an announced acquisition, divestment, merger or
    offer moving later, or being postponed. A delivery project's delay is `project_delay`, a product's is
    `launch_delayed`.
21. Organisation changed (`organisation_change`) is the issuer changing its organisational structure: units merged,
    functions moved, business areas or units formed or removed, or the management team's structure changed (roles
    added, removed or redefined, reporting lines moved). A change of reporting segments is `segment_change`. A
    reorganisation to cut costs or staff is `restructuring`. A person joining or leaving an existing role takes the
    executive labels alone.
22. Guidance basis changed (`guidance_rebased`) is the guidance restated for a changed basis (a divestment, an
    acquisition, an accounting change, the share count) where the release does not call the outlook better or worse.
    If it does, the guidance label for that direction applies as well. A statement of what the guidance includes or
    excludes, without restating it, is not `guidance_rebased`.
23. Regulatory filing submitted (`regulatory_filing`) is the issuer applying for a product's or an operation's
    authorisation, permit or approval: a marketing authorisation application, an FDA submission, an environmental
    permit. The decision is `regulatory_approval` or `approval_rejected`. A competition filing for a deal stays with
    `competition_clearance`. A filing the release only plans or prepares is not `regulatory_filing`.
24. Bonds repurchased (`bond_buyback`) is the issuer buying back, tendering for or redeeming early its own bonds or
    notes. A share buyback is `buyback_started` or `buyback_trades`.

## The recheck

`recheck` writes `recheck_NNN.md`. For each labelled release it shows the title and every sentence that matches all the
patterns of an E3 label in `event_labels.E3`. Each sentence lists the E3 labels it may carry, and the release lists the
E3 labels it already has. The patterns are wide on purpose, so the teacher, not the pattern, decides. The teacher
answers each listed release with one `amend` line, `{"document_id": ..., "labels": {...}}`, with an empty `labels` when
no E3 label applies. The rules above apply as in a full labelling. A release with no matching sentence is taken to carry
no E3 label. `recheck` prints how many sentences the teacher already labelled E3 the patterns find, which bounds what
they miss.
