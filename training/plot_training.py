"""Plot the measured training history and development speech metrics."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results"))
    args=p.parse_args()
    folder=args.results
    history=[json.loads(line) for line in (folder/"history.jsonl").read_text().splitlines()]
    baseline=json.loads((folder/"baseline_validation.json").read_text())["val_mel"]
    selection=json.loads((folder/"selection.json").read_text())
    epochs=[r["epoch"] for r in history]
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    blue,red,green="#286699","#bf5738","#247454"
    mel,loss,wer,cosine=axes.ravel()
    mel.plot(epochs,[r["train_mel"] for r in history],color=blue,label="Обучение")
    mel.plot([0]+epochs,[baseline]+[r["val_mel"] for r in history],color=red,label="Валидация")
    mel.set(title="Восстановление спектрограммы",ylabel="Средняя абсолютная ошибка mel")
    mel.legend(frameon=False)
    loss.plot(epochs,[r["loss_g"] for r in history],color=blue,label="Генератор")
    loss.set(title="Состязательное обучение",ylabel="Потери генератора")
    disc=loss.twinx()
    disc.plot(epochs,[r["loss_d"] for r in history],color=red,label="Дискриминатор")
    disc.set_ylabel("Потери дискриминатора",color=red)
    lines=[loss.get_lines()[0],disc.get_lines()[0]]
    loss.legend(lines,[l.get_label() for l in lines],frameon=False)
    rows=sorted((r for r in selection["candidates"].values() if r.get("flow",1)==1),key=lambda r:r["epoch"])
    blended=[r for r in selection["candidates"].values() if r.get("flow",1)<1]
    selected=selection["candidates"][selection["selected"]]
    for ax,column,title,ylabel in [(wer,"wer","Разборчивость на 16 фразах","WER"),(cosine,"cosine","Сходство голоса с первой записью","Косинус WeSpeaker")]:
        ax.plot([r["epoch"] for r in rows],[r["full"][column] for r in rows],color=blue,marker="o")
        if blended:
            ax.scatter([r["epoch"] for r in blended],[r["full"][column] for r in blended],color="#926a9d",
                       marker="x",s=45,label="Интерполяция потока")
        ax.axhline(selection["teacher"][column],color=green,linestyle="--",label="Qwen 0.6B")
        ax.scatter([selected["epoch"]],[selection["selected_scores"][column]],color=red,s=65,zorder=4,label="Итоговая модель")
        ax.legend(frameon=False)
        ax.set(title=title,ylabel=ylabel)
    wer.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes.ravel():
        ax.set_xlabel("Эпоха")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=7))
        ax.grid(axis="y",color="#d8dfe3",alpha=.7)
        ax.spines["top"].set_visible(False)
    out=folder/"training.png"
    fig.savefig(out,dpi=150)
    plt.close(fig)
    print(out)


if __name__=="__main__":
    main()
