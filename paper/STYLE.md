# Style guide for this report

This guide sets the writing rules for `main.tex`. It was built in three steps: read twelve
well-regarded papers and note what their authors do, borrow the working habits of the AP
Stylebook and the Chicago Manual of Style (one rule per decision, consistency over taste,
plain words), and add a checklist taken from Wikipedia's "Signs of AI writing" page.

## 1. Papers studied

| Paper | arXiv | Why it is here |
|---|---|---|
| Vaswani et al., Attention Is All You Need | 1706.03762 | compact abstract with numbers |
| Kingma and Ba, Adam | 1412.6980 | method stated before claims |
| He et al., Deep Residual Learning | 1512.03385 | gap posed as one question |
| Ioffe and Szegedy, Batch Normalization | 1502.03167 | defines its one new term in place |
| McMahan et al., Communication-Efficient Learning (FedAvg) | 1602.05629 | closest topic, numbered contributions |
| Alistarh et al., QSGD | 1610.02132 | compression trade-off, run-in headings |
| Zhang et al., Rethinking Generalization | 1611.03530 | a negative finding stated plainly |
| Frankle and Carbin, Lottery Ticket Hypothesis | 1803.03635 | labels conjecture as conjecture |
| Kaplan et al., Scaling Laws | 2001.08361 | findings list, empirical fits |
| Douillard et al., DiLoCo | 2311.08105 | the work this report builds on |
| Douillard et al., Streaming DiLoCo | 2501.18512 | says outright that it is a simulation |
| Poggiolini et al., GN model derivation | 1209.0394 | optics register, named assumptions |

Three were read in full (Attention, Adam, Batch Normalization). The other nine were read to
roughly the end of their experiments, so their conclusions and appendices were not seen.

## 2. What these papers do

**Abstract.** One paragraph of six to nine full sentences in the order context, gap, method,
result, implication. Results carry a number, a unit and a baseline ("28.4 BLEU", "1.8x
faster"). Method detail and hyperparameters stay out.

**Introduction.** It opens with a statement about the field, not about the paper. The gap is
one question or one named problem. Contributions come as a short list, each beginning "we
show", "we find" or "we propose".

**Sentences.** Most run 15 to 25 words. The machine-learning papers use active "we"; the
optics paper uses the passive. Methods are in the present tense, what was run is in the past
tense, and what a table shows is in the present tense. Colons introduce lists, semicolons
separate list items, and dashes are rare.

**Claims.** Results are stated without hedging and with the baseline beside them. Hedging is
kept for conjecture and is labelled ("we conjecture (but do not empirically show)").
Negative results are stated as flatly as positive ones. The newer papers have a limitations
section, and Streaming DiLoCo says in the body that its timing results are "only a
simulation".

**Structure.** Run-in bold headings divide sections. A paragraph opens with its point.
Experiments are introduced by the question they answer. Captions are self-contained: they
say what is plotted, the setting, and what to notice.

**Conclusion.** Short. It restates what was found and names what is still open.

**Habits in these papers that we do not copy.** "Remarkably", "dramatically", "a series of
breakthroughs", "Interestingly," as an opener, and "significantly" used without a test.

## 3. Rules for this report

1. Write full sentences. No fragments in running text ("Simulation only." is a fragment).
2. Aim for 15 to 25 words a sentence and vary the length. Split anything over 35.
3. Use "we" and the active voice for what we did. Use the passive for the link model, where
   the actor does not matter.
4. Tense: present for the method and for what a table shows, past for what was run.
5. No colons, semicolons or dashes in running text. Rewrite as two sentences or use a comma
   with a conjunction. Number ranges use "to" in text and an en dash only in table headings.
6. Every number carries its unit, its spread and its number of seeds on first use. A result
   from one seed is called that.
7. State the baseline with every comparison ("3.0 times the 16-bit rate").
8. Plain verbs: "is", "has", "uses", "shows", "costs". No "serves as", "leverages",
   "enables", "showcases".
9. No intensifiers and no evaluative adjectives. "Significant" is used only with a test.
10. Define a term once, where it first appears, and then keep the same word for it.
11. Negative results and limits are stated in the section where they arise, and collected in
    a limitations section.
12. Captions say what is plotted, the setting, and the one thing to read from the figure.
13. Sentence case in headings. Bold only for run-in headings and the contribution list.
14. Consistent spelling: "fiber", "datacenter", "end of life", "bits per value".

## 4. Checklist from Wikipedia's "Signs of AI writing"

Checked on every pass of the text:

- **Inflated significance.** No "pivotal", "crucial", "key role", "underscores", "highlights
  the importance", "evolving landscape", "testament", "sets the stage".
- **AI vocabulary.** None of: additionally, align with, bolster, crucial, delve, emphasize,
  enduring, enhance, foster, garner, highlight (verb), interplay, intricate, landscape, key
  (adjective), leverage, meticulous, multifaceted, pivotal, robust, showcase, tapestry,
  underscore, valuable, vibrant.
- **Avoiding "is".** No "serves as", "stands as", "functions as", "represents" where "is"
  will do.
- **Negative parallelism.** No "not X but Y", "not just X but also Y", "rather than X, Y",
  or "X, not Y" used as a flourish. Say what is true and stop.
- **Rule of three.** No triplets for rhythm. A list has three items only when there are
  three things.
- **Trailing "-ing" analysis.** No sentence that ends in ", highlighting ...", ", ensuring
  ...", ", reflecting ...".
- **Vague attribution.** No "studies show" or "experts argue" without a citation.
- **Outline endings.** No "despite these challenges" paragraph and no "future outlook".
- **Formatting tells.** No title case, no scattered bold, no bold-label bullet lists in
  prose, no em dashes, no curly-quote inconsistencies.
- **Uniform rhythm.** Sentences should not all be the same short length. A run of clipped
  eight-word sentences is as much a tell as a run of long ones.

The Wikipedia page itself notes that these signs are observations, not proof, and that human
writing shows them too. They are used here as an editing checklist.
