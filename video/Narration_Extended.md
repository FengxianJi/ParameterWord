# ParameterWord — A Word-like System for Parametric Documents

## 00:00  ParameterWord

Imagine that your company changes its remote work policy. You used to give three business days of notice. Now you need five. If a model has already learned the old rule, how do you change it?

## 00:12  One question, two correct answers

An employee filing a new request needs the current rule. An auditor reviewing an older request needs the rule that applied at the time. The question is identical. The document version determines the answer.

## 00:24  What makes a document editable?

ParameterWord gives model knowledge a document interface. The document organizes facts into blocks. The compiler writes those blocks into parameters. The studio lets an editor revise, query, and restore them.

## 00:38  From text to evidence

Consider a passage about electricity demand in Alberta. One sentence says that generators, like other mechanical devices, fail from time to time. That sentence answers two different questions. What kind of devices are generators? And how often do they fail?

## 00:53  A summary for the whole document

A frozen language model reads the entire document and writes a short summary. We ask for the topic, the main entities, and the central claim or outcome. We pair a fixed summary question with that generated answer, and train a dedicated block to recall it.

## 01:09  Keep shared evidence together

For local facts, we sort the registered questions by the start of their supporting sentences. Questions with the same evidence stay together, even when they ask for different attributes. Here, seven questions form three groups, with three, two, and two questions each.

## 01:25  One adapter, four regions

In this experiment, a single low rank adapter has one hundred and twenty eight coordinates. The first thirty two hold the global summary. The remaining three regions hold the local groups. To read a block, the scheduler activates its assigned coordinates.

## 01:39  What changes during a write?

Suppose we edit the failure frequency. Only the blue region is trainable during that update. We replay the other two facts in the same region to help preserve their answers. A local write leaves the summary parameters untouched. A change to the main claim may require a separate summary update.

## 01:57  Which block should answer?

At read time, the scheduler compares the query with registered questions in the selected version. For a paraphrase, it checks whether answering either question would also answer the other. When a single match is insufficient, the reader can expand the evidence it considers.

## 02:12  Three ways to compile an edit

The first compiler learns low rank updates to the attention layer. The second generates factors from the revised sentence and refines the final layer locally. The third learns a prefix of keys and values. All three leave the backbone weights frozen.

## 02:27  Write the original policy

Now let's follow a recorded session in ParameterWord Studio. On the left, the editor enters the remote work rule, registers a question, and supplies the target answer. The first version requires three business days of notice.

## 02:41  Read the current version

We ask how much notice is required for remote work. The answer panel returns three business days. That gives us a baseline before the edit.

## 02:50  Revise the draft

We change the notice period from three to five business days and update the target answer. Look at the answer panel. It still shows three days from the earlier query. Editing the draft has not published a new version.

## 03:03  Publish version two

After compilation and validation, the version indicator changes to two. The operation log now records both the original write and the update.

## 03:12  Repeat the same question

We leave the wording of the question unchanged. This time the current version answers five business days.

## 03:19  Inspect version one

Next we select version one for this read. The answer returns to three business days, while the current version is still version two. A historical read changes what this request sees without changing the document for everyone else.

## 03:33  Roll back to version one

Now we make a different choice. We restore the earlier policy. The system creates version three and points it to the block from version one. Version two remains in the log, so the intervening change is still auditable.

## 03:46  Verify the restored policy

With the selector back on the current version, we repeat the question. Three business days is now the current answer again.

## 03:53  A second case: Asteria

A second recorded example shows how deactivation works. In this fictional document, version two gives the capital of Asteria as Lunaris.

## 04:03  Restore the earlier fact

After rollback, version three returns the earlier capital, Solis. We now deactivate the unit using the control at the bottom of the editor.

## 04:12  Deactivate the unit

Version four marks the unit as inactive. The current view no longer serves this fact. The historical blocks are still available.

## 04:21  Read the archive

We explicitly select version two. The answer is Lunaris again. The active version stays at four, so reading the archive does not reactivate the unit.

## 04:31  How we tested the system

We evaluated three hundred and eighty edits across seventy five documents, using two language models. Each event has one target question and six controls. The controls check what should stay the same. We mask the replacement answer in the post-edit context.

## 04:47  Writing the answer is only one test

All six configurations recalled the supervised target for every edit. Yet between nine and thirteen percent of edits were unsafe under the paper's unfiltered evaluation. An edit can write the requested answer correctly and still break a previously correct control.

## 05:02  What does refinement add?

To isolate local refinement, we held the prompts and selected blocks fixed. Direct generation recalled zero targets on one model and only one on the other. After refinement, both recovered all three hundred and eighty registered targets. This measures supervised recall.

## 05:18  Can the model handle new wording?

In a separate test, we changed the wording of the questions. With the correct block supplied, accuracy ranged from about ninety six to one hundred percent. With the block disabled or a wrong block selected, it fell to zero. This experiment isolates block access from routing accuracy.

## 05:35  Accuracy depends on the operation

The lifecycle tests combine multiple edits in the same document. Rollback accuracy ranged from about eighty five to ninety percent. Deactivation was harder, at roughly sixty four to sixty seven percent. Even when the version pointer is correct, the model still has to produce the right answer.

## 05:53  Why rollback is fast

A local update took about one to two and a half seconds in our studio tests. Rollback took roughly ten to twenty six milliseconds, because it reuses a previously compiled block. These are backend timings with the models already loaded.

## 06:07  What survives an interruption?

We also interrupted the process on either side of the version switch. All twelve interruptions before the switch preserved the previous version. All twelve after the switch exposed the newly committed version. These short tests cover a specific failure point.

## 06:22  What remains difficult?

The study uses controlled edits and registered questions. Some replacement answers are intentionally counterfactual. Real documents can contain conflicting evidence and changes that affect several blocks. A correct target answer alone cannot certify that the whole document is consistent.

## 06:39  ParameterWord

Return to our remote work policy. We changed one rule, checked two versions, and restored the original answer. ParameterWord makes those operations explicit, so an editor can inspect what changed and choose which version to use.

# Hands-on walkthrough — protecting neighboring facts


## 06:56  Register the policy

Let's finish with a hands-on question. Can we change one rule without changing two others? Here in the studio, annual leave requires three days of notice, sick leave requires seven, and parental leave requires nine. For this first run, we'll use the compiler that refines a generated adapter. I register a question about annual leave and enter three as the answer. When I click compile, the studio trains the block and checks whether it can reproduce that number. The first entry in the history confirms that version one is now available. Let's ask the question. The answer is three, just as the policy says.

## 07:31  Protect two answers

Now I change the annual leave requirement to five days. I leave the other two sentences alone. The target field says five. The answer on the right still shows our earlier reading of three. Before submitting this draft, I open the verification panel. Full Gate lets me specify two answers that should stay the same after this edit. For the first check, I ask about sick leave and enter seven days. For the second, I ask about parental leave. That answer must remain nine. I submit the update. The studio checks the protected text, then compares answers with the candidate block switched off and on.

## 08:06  Inspect a rejected edit

Watch the red message. The second protected answer was correct before activation and wrong afterward. The block learned the new annual leave rule, but it interfered with the parental leave answer. Look at the history. There is still only one version. The candidate was never published. I'll ask about annual leave again. The active version still answers three days.

## 08:27  Check a conflicting revision

Let's repeat the edit in a separate session, using the same backbone and a locally trained low-rank adapter. I compile the same starting policy so the two sessions have an identical baseline. The first version again gives us three days. I enter five as the new target and enable the same two checks. The protected answers are still seven and nine. This time I'll deliberately change the sick leave sentence to eight days as well. The studio stops the update before training. It cannot find the seven days we asked it to protect. I restore seven in the second sentence. Annual leave is now the only rule that changes.

## 09:03  Publish and compare

Let's compile the corrected draft and run both checks again. This time the target is correct, and both protected answers survive activation. Version two appears at the top of the history. Asking about annual leave now gives us five days. I select version one from the menu. This changes which version the next query reads. The earlier answer is three. Notice that version two is still the current version.

## 09:28  Roll back and verify

To make the earlier rule current again, I click the rollback button. The studio creates version three and points it to the original block. The current answer is back to three days. We can still open version two. Its answer remains five, even after the rollback. Switching back to the current version brings us back to three. That gives an editor a record of what was published, what was restored, and which rule is in use today.
