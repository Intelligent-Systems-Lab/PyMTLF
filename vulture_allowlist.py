"""vulture allowlist: names reported at confidence 60 when the check was enabled.

Each comment gives the reason these names are reported and what removes them.
A name is global to vulture, so an entry also hides a same-named new symbol;
scripts/lint.py fails on entries vulture no longer reports.
"""

# Pydantic schema fields in wire/ and models.py: read by validation and model_dump,
# never by attribute name; the schema stays (permanent).
_.code  # unused variable
_.notif_id  # unused variable
_.notif_uri  # unused variable
_.event_subs  # unused variable
_.cons_trig_notif  # unused variable
_.target_period  # unused variable
_.expiry_time  # unused variable
_.time_model_needed  # unused variable
_.report_condition  # unused variable
_.nf_consumer_info  # unused variable
_.model_provision_extension  # unused variable
_.inference_data  # unused variable
_.model_file  # unused variable
_.spatial_validity  # unused variable
_.additional_model_information  # unused variable
_.ml_event_notifications  # unused variable
_.event_notifications  # unused variable
_.instance  # unused variable
_.failure_event_reports  # unused variable
_.sampling_ratio  # unused variable
_.model_accuracy_indication  # unused variable
_.model_metric  # unused variable
_.accuracy_threshold  # unused variable
_.inference_count  # unused variable
_.monitor_interval  # unused variable
_.accuracy_met  # unused variable
_.MonitorInterval  # unused variable
_.data_statistical_properties  # unused variable
_.input_events  # unused variable
_.ml_training_event  # unused variable
_.failure_code  # unused variable
_.delay_event_indicator  # unused variable
_.delay_cause  # unused variable
_.area_information  # unused variable
_.maximum_values  # unused variable
_.minimum_values  # unused variable
_.ml_model_accuracy  # unused variable
_.training_data_info  # unused variable
_.status_report  # unused variable
_.buffered_notifications  # unused variable
_.maximum_notification_count  # unused variable
_.buffered_notification_duration  # unused variable
_.maximum_report_count  # unused variable
_.monitoring_duration  # unused variable
_.partition_criteria  # unused variable
_.group_reporting_time  # unused variable
_.notification_flag  # unused variable
_.notification_flag_instruction  # unused variable
_.muting_setting  # unused variable
_.intended_group_count  # unused variable
_.resolved_smf_target_count  # unused variable
_.active_peer_resource_count  # unused variable
_.pending_cleanup_peer_resource_count  # unused variable
_.total_volume  # unused variable
_.ul_volume  # unused variable
_.dl_volume  # unused variable
_.total_nb_of_packets  # unused variable
_.ul_nb_of_packets  # unused variable
_.dl_nb_of_packets  # unused variable
_.ul_throughput  # unused variable
_.dl_throughput  # unused variable
_.ul_packet_throughput  # unused variable
_.dl_packet_throughput  # unused variable
_.volume_measurement  # unused variable
_.throughput_measurement  # unused variable
_.event_type  # unused variable
_.user_data_usage_measurements  # unused variable
_.achieved_sampling_ratio  # unused variable

# app.py: permanent, called from run.py, outside the scanned src/
_.create_app  # unused function

# config.py: settings field validated on load, never read in src/; dropped in U5 with the key
#  reduction
_.binding_host  # unused variable
_.probe_attempts  # unused variable
_.purpose  # unused variable
_.consent  # unused variable
_.level  # unused variable
_.cutover  # unused variable

# config.py: permanent, called from run.py and tools/, outside the scanned src/
_.load_settings  # unused function

# core/accuracy_policy.py: field written but never read in src/; removed by U1
_.report_count  # unused variable

# core/artifacts.py: called only from tests (O-03); removed by U1
_.inventory  # unused method
_.protected_delete  # unused method

# core/bundle_builder.py, core/fl_workspace.py, core/seed_import.py: permanent, assigned on
#  tarfile.TarInfo, read by tarfile
_.mtime  # unused attribute

# core/bundle_builder.py, core/seed_import.py: permanent, assigned on tarfile.TarInfo, read by
#  tarfile
_.uid  # unused attribute
_.gid  # unused attribute
_.uname  # unused attribute
_.gname  # unused attribute

# core/collection_relay.py: field written but never read in src/; removed by ML2
_._timeout  # unused attribute

# core/dataset.py: field written but never read in src/; removed by ML2
_.scope_record_counts  # unused variable
_.callback_count  # unused variable
_.malformed_records  # unused variable

# core/dataset.py: called only from tests (O-03); removed by ML2
_.put_training_data_descriptor  # unused method

# core/dataset.py: no callers; removed by ML2
_.delete_training_data_descriptor  # unused method

# core/dataset.py: called only from tests (O-03); removed by ML2
_._descriptor_snapshot  # unused method

# core/dataset.py: no callers; removed by ML2
_.ready_snapshots  # unused method

# core/dataset.py: called only from tests (O-03); removed by ML2
_._resolve  # unused method
_._matches_scope  # unused method

# core/fl_artifacts.py: field written but never read in src/; removed by U1
_.local_artifact_digest  # unused variable
_.lower_round_ind  # unused variable
_.lower_global_artifact_digest  # unused variable
_.artifact_role  # unused variable
_.model_identity  # unused variable

# core/fl_artifacts.py: called only from tests (O-03); removed by U1
_.validate_tensor_compatibility  # unused function

# core/fl_branch.py: no callers; removed by U4
_._ensure_dispatch_active  # unused method

# core/fl_candidate_orchestration.py: field written but never read in src/; removed by U1
_.FEATURE_NOT_SUPPORTED  # unused variable
_.establishment_intents  # unused variable
_.pool_revision  # unused variable

# core/fl_candidate_orchestration.py: called only from tests (O-03); removed by U1
_.discovery_snapshot  # unused method
_.deactivate  # unused method
_.pending_delete_intents  # unused method
_.evaluate_completion  # unused method

# core/fl_client.py: field written but never read in src/; removed by U3
_.protocol_image_dataset  # unused variable

# core/fl_experiment.py: called only from tests (O-03); removed by U5
_.is_retired  # unused method
_.retired_plan_ids  # unused method

# core/fl_orchestration.py: no callers; removed by U5
_.TopLevelCoordinator  # unused class

# core/fl_root.py: field written but never read in src/; removed by U5
_.prepared_leaf_nf_instance_ids  # unused variable
_.candidate_nf_instance_ids  # unused variable

# core/fl_root.py: called only from tests (O-03); removed by U5
_.requests  # unused method
_.wait_for_state  # unused method

# core/fl_root.py: no callers; removed by U5
_._active_branch_groups  # unused method

# core/fl_round_model_distribution.py: called only from tests (O-03); removed by U4
_.update_consumers  # unused method

# core/fl_server.py: field written but never read in src/; removed by U4
_.termination_cleanup_failure  # unused variable

# core/fl_server.py: no callers; removed by U4
_._set_hierarchy_state  # unused method

# core/fl_workspace.py: no callers; removed by U1
_.FLArtifactUnavailableError  # unused class

# core/fl_workspace.py: called only from tests (O-03); removed by U1
_.inspect_artifact  # unused method

# core/fl_workspace.py: no callers; removed by U1
_.claim_artifact  # unused method

# core/fl_workspace.py: called only from tests (O-03); removed by U1
_.republish_validation_candidate  # unused method

# core/image_classification.py: field written but never read in src/; removed by U1
_.test_sample_count  # unused variable
_.evaluated_at  # unused variable

# core/image_classification.py: called only from tests (O-03); removed by U1
_.evaluate  # unused method

# core/model_records.py: called only from tests (O-03); removed by U1
_.initialize_seed_catalog  # unused function
_.validate_catalog_publications  # unused function

# core/monitor_store.py: no callers; removed by U1
_.find_for_subscription  # unused method

# core/notification_delivery.py: field written but never read in src/; removed by U1
_.resource_revision  # unused variable

# core/notification_delivery.py: called only from tests (O-03); removed by U1
_.delivered_version  # unused method
_._deliver  # unused method

# core/nwdaf_context.py: field written but never read in src/; removed by ML1
_.resetting  # unused variable

# core/publication.py: called only from tests (O-03); removed by U1
_.resume  # unused method

# core/seed_catalog.py: field written but never read in src/; removed by U1
_.SeedModel  # unused variable

# core/seed_catalog.py: no callers; removed by U1
_.version_entry  # unused method

# core/seed_import.py: permanent, called from tools/import_seed_model.py, outside the scanned src/
_.build_seed_bundle  # unused function

# core/training_jobs.py: called only from tests (O-03); removed by U1
_.job_for_dataset  # unused method
