def csv(slot, df, name):
    slot.download_button("Xuất CSV", df.to_csv(index=False).encode("utf-8-sig"),
                         name+".csv", "text/csv", icon=":material/download:",
                         width="stretch", on_click="ignore", key="export_"+name)
