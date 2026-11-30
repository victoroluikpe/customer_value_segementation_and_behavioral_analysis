import dagshub
import mlflow

def setup_mlflow():
    
    dagshub.init(repo_owner='victoroluikpe', 
                repo_name='customer_value_segementation_and_behavioral_analysis', 
                mlflow=True)
    mlflow.set_experiment("vault_chain_customer_segmentation_project")