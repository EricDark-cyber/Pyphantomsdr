"""Network Info tables for the TETRA control-channel decoder."""
from __future__ import annotations

from PySide6 import QtWidgets


CALL_TYPES = {0: "Indiv", 1: "Group", 2: "P2MP", 3: "Broadcast"}

CURRENT_CELL_FIELDS = [
    ("SystemCode", "system_code", "BSCH"),
    ("ColorCode", "colour", "BSCH"),
    ("TimeSlot", "timeslot", "BSCH"),
    ("Frame", "frame", "BSCH"),
    ("MultiFrame", "multiframe", "BSCH"),
    ("SharingMode", "sharing_mode", "BSCH"),
    ("TSReservedFrames", "ts_reserved_frames", "BSCH"),
    ("UPlaneDTX", "uplane_dtx", "BSCH"),
    ("Frame18Extension", "frame18_extension", "BSCH"),
    ("MCC", "mcc", "BSCH"),
    ("MNC", "mnc", "BSCH"),
    ("NeighbourCellBroadcast", "neighbour_cell_broadcast", "BSCH"),
    ("CellServiceLevel", "cell_service_level", "BSCH"),
    ("LateEntryInfo", "late_entry_info", "BSCH"),
    ("Main_Carrier", "main_carrier", "System information"),
    ("Frequency_Band", "frequency_band", "System information"),
    ("Offset", "frequency_offset", "System information"),
    ("Duplex_Spacing", "duplex_spacing", "System information"),
    ("Reverse_Operation", "reverse_operation", "System information"),
    ("NumberOfCommon_SC", "number_common_sc", "System information"),
    ("MS_TXPwr_Max_Cell", "ms_txpow_max_cell", "System information"),
    ("RXLevel_Access_Min", "rxlevel_access_min", "System information"),
    ("Access_Parameter", "access_parameter", "System information"),
    ("Radio_Downlink_Ttimeout", "radio_downlink_timeout", "System information"),
    ("Hyperframe_or_Cipher_key_flag", "hyperframe_or_cipher_key_flag", "System information"),
    ("Hyperframe", "hyperframe", "System information"),
    ("Cipher_key", "cipher_key", "System information"),
    ("Optional_field_flag", "optional_field_flag", "System information"),
    ("Optional_field_value", "optional_field_value", "System information"),
    ("Location_Area", "location_area", "System information"),
    ("Subscriber_Class", "subscriber_class", "System information"),
    ("Registration_required", "registration_required", "System information"),
    ("De_registration_required", "de_registration_required", "System information"),
    ("Priority_cell", "priority_cell", "System information"),
    ("Cell_never_uses_minimum_mode", "cell_never_uses_minimum_mode", "System information"),
    ("Migration_supported", "migration_supported", "System information"),
    ("System_wide_services", "system_wide_services", "System information"),
    ("TETRA_voice_service", "tetra_voice_service", "System information"),
    ("Circuit_mode_data_service", "circuit_mode_data_service", "System information"),
    ("SNDCP_Service", "sndcp_service", "System information"),
    ("Air_interface_encryption", "air_interface_encryption", "System information"),
    ("Advanced_link_supported", "advanced_link_supported", "System information"),
    ("Network_Cell_reselect_parameters", "network_cell_reselect_parameters", "D_NWRK_BROADCAST"),
    ("Network_Cell_service_level", "network_cell_service_level", "D_NWRK_BROADCAST"),
    ("Network_Time", "network_network_time", "D_NWRK_BROADCAST"),
    ("Local_time_offset_sign", "network_local_time_offset_sign", "D_NWRK_BROADCAST"),
    ("Local_time_offset", "network_local_time_offset", "D_NWRK_BROADCAST"),
    ("Number_of_Neighbour_cells_element", "network_number_of_neighbour_cells_element", "D_NWRK_BROADCAST"),
    ("Main frequency", "main_frequency", "Calculated"),
]

NEIGHBOUR_FIELDS = [
    ("Cell_identifier", "cell_identifier"),
    ("Cell_reselection_types_supported", "cell_reselection_types_supported"),
    ("Neighbour_cell_synchronised", "neighbour_cell_synchronised"),
    ("Neighbour_cell_service_level", "neighbour_cell_service_level"),
    ("Main_carrier_number", "main_carrier_number"),
    ("Main_carrier_number_extension", "main_carrier_number_extension"),
    ("Neighbour_MCC", "neighbour_mcc"),
    ("Neighbour_MNC", "neighbour_mnc"),
    ("Neighbour_LA", "neighbour_la"),
    ("Maximum_MS_transmit_power", "maximum_ms_transmit_power"),
    ("Minimum_RX_access_level", "minimum_rx_access_level"),
    ("Subscriber_class", "subscriber_class"),
    ("Registration_required", "registration_required"),
    ("De_registration_required", "de_registration_required"),
    ("Priority_cell", "priority_cell"),
    ("Cell_never_uses_minimum_mode", "cell_never_uses_minimum_mode"),
    ("Migration_supported", "migration_supported"),
    ("System_wide_services", "system_wide_services"),
    ("TETRA_voice_service", "tetra_voice_service"),
    ("Circuit_mode_data_service", "circuit_mode_data_service"),
    ("SNDCP_Service", "sndcp_service"),
    ("Air_interface_encryption", "air_interface_encryption"),
    ("Advanced_link_supported", "advanced_link_supported"),
    ("Timeshare_cell_and_AI_encryption", "timeshare_cell_and_ai_encryption"),
    ("TDMA_frame_offset", "tdma_frame_offset"),
    ("OutOfBuffer", "out_of_buffer"),
]


def _value(value):
    return "—" if value is None else str(value)


def _call_rows(control):
    groups = control.groups() if callable(getattr(control, "groups", None)) else []
    names = {group.get("ssi"): group.get("name") for group in groups if group.get("name")}
    rows = []
    for call_id, call in sorted((control.calls or {}).items(), key=lambda item: item[0]):
        encrypted = call.get("encrypted")
        duplex = call.get("duplex")
        destination = names.get(call.get("to"), _value(call.get("to") or None))
        rows.append([
            call_id,
            CALL_TYPES.get(call.get("type"), _value(call.get("type"))),
            _value(call.get("from") or None),
            destination,
            _value(call.get("carrier")),
            control._slot_names(call.get("assigned_slot", 0)),
            "—" if encrypted is None else ("Encrypted" if encrypted else "Clear"),
            "—" if duplex is None else ("Simplex" if duplex == 0 else "Duplex" if duplex == 1 else str(duplex)),
        ])
    return rows


def _group_rows(control):
    groups = control.groups() if callable(getattr(control, "groups", None)) else []
    return [[group.get("ssi"), group.get("name") or "", _value(group.get("priority"))] for group in groups]


def _current_cell_rows(control):
    info = control.current_cell_info() if callable(getattr(control, "current_cell_info", None)) else {}
    rows = []
    for label, key, comment in CURRENT_CELL_FIELDS:
        value = info.get(key)
        if key == "main_frequency" and value is not None:
            value = "%s Hz" % value
        rows.append([label, _value(value), comment])
    return rows


def _neighbour_rows(control):
    neighbours = list(getattr(control, "neighbours", []) or [])
    neighbours.sort(key=lambda item: item.get("cell_identifier", -1))
    rows = []
    for label, key in NEIGHBOUR_FIELDS:
        row = [label]
        for neighbour in neighbours[:32]:
            row.append(_value(neighbour.get(key)))
        rows.append(row)
    return rows


def _raw_text(control):
    messages = list(getattr(control, "raw_messages", []) or [])
    return "\n".join(message.get("text", "") for message in messages[-100:])


def _fill_table(table, rows):
    table.setRowCount(len(rows))
    for row_index, row in enumerate(rows):
        for column_index, value in enumerate(row):
            table.setItem(row_index, column_index, QtWidgets.QTableWidgetItem(str(value)))


class TetraNetworkInfoDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("TETRA Network Info")
        self.resize(1200, 750)
        layout = QtWidgets.QVBoxLayout(self)
        self.tabs = QtWidgets.QTabWidget()
        layout.addWidget(self.tabs)

        self.calls_table = self._table(["Call ID", "Type", "From", "To", "Carrier", "Time slot", "Encrypted", "Duplex"])
        calls_page = QtWidgets.QWidget()
        calls_layout = QtWidgets.QVBoxLayout(calls_page)
        calls_layout.addWidget(self.calls_table)
        self.raw_log = QtWidgets.QTextEdit()
        self.raw_log.setReadOnly(True)
        self.raw_log.setPlaceholderText("Messages CMCE/SDS validés")
        calls_layout.addWidget(self.raw_log)
        self.tabs.addTab(calls_page, "Calls")

        self.groups_table = self._table(["GSSI", "Name", "Priority"])
        groups_page = QtWidgets.QWidget()
        groups_layout = QtWidgets.QVBoxLayout(groups_page)
        groups_layout.addWidget(self.groups_table)
        self.tabs.addTab(groups_page, "Groups")

        self.current_table = self._table(["Parameter", "Value", "Comment"])
        current_page = QtWidgets.QWidget()
        current_layout = QtWidgets.QVBoxLayout(current_page)
        current_layout.addWidget(self.current_table)
        self.tabs.addTab(current_page, "Current cell")

        self.neighbour_table = self._table(["Parameter"] + [str(index + 1) for index in range(32)])
        neighbour_page = QtWidgets.QWidget()
        neighbour_layout = QtWidgets.QVBoxLayout(neighbour_page)
        neighbour_layout.addWidget(self.neighbour_table)
        self.tabs.addTab(neighbour_page, "Neighbour cell")

    @staticmethod
    def _table(headers):
        table = QtWidgets.QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        return table

    def update(self, control):
        if control is None:
            _fill_table(self.calls_table, [])
            _fill_table(self.groups_table, [])
            _fill_table(self.current_table, [])
            _fill_table(self.neighbour_table, [])
            self.raw_log.clear()
            return
        _fill_table(self.calls_table, _call_rows(control))
        _fill_table(self.groups_table, _group_rows(control))
        _fill_table(self.current_table, _current_cell_rows(control))
        _fill_table(self.neighbour_table, _neighbour_rows(control))
        self.raw_log.setPlainText(_raw_text(control))
