use async_trait::async_trait;
use chroma_error::{ChromaError, ErrorCodes};
use chroma_sysdb::SysDb;
use chroma_system::{Operator, OperatorType};
use chroma_types::{CollectionUuid, ListAttachedFunctionsError};
use std::fmt::{Debug, Formatter};
use thiserror::Error;

#[derive(Clone, Debug, Default)]
pub struct FetchMinAttachedFunctionCompletionOffsetOperator {}

pub struct FetchMinAttachedFunctionCompletionOffsetInput {
    pub sysdb_client: SysDb,
    pub collection_id: CollectionUuid,
}

impl Debug for FetchMinAttachedFunctionCompletionOffsetInput {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FetchMinAttachedFunctionCompletionOffsetInput")
            .field("collection_id", &self.collection_id)
            .finish()
    }
}

#[derive(Debug)]
pub struct FetchMinAttachedFunctionCompletionOffsetOutput {
    pub min_completion_offset: Option<u64>,
}

#[derive(Error, Debug)]
pub enum FetchMinAttachedFunctionCompletionOffsetError {
    #[error(transparent)]
    ListAttachedFunctions(#[from] ListAttachedFunctionsError),
}

impl ChromaError for FetchMinAttachedFunctionCompletionOffsetError {
    fn code(&self) -> ErrorCodes {
        match self {
            FetchMinAttachedFunctionCompletionOffsetError::ListAttachedFunctions(err) => err.code(),
        }
    }
}

#[async_trait]
impl
    Operator<
        FetchMinAttachedFunctionCompletionOffsetInput,
        FetchMinAttachedFunctionCompletionOffsetOutput,
    > for FetchMinAttachedFunctionCompletionOffsetOperator
{
    type Error = FetchMinAttachedFunctionCompletionOffsetError;

    fn get_type(&self) -> OperatorType {
        OperatorType::IO
    }

    async fn run(
        &self,
        input: &FetchMinAttachedFunctionCompletionOffsetInput,
    ) -> Result<
        FetchMinAttachedFunctionCompletionOffsetOutput,
        FetchMinAttachedFunctionCompletionOffsetError,
    > {
        // TODO: replace with a server-side MIN(completion_offset) aggregate so
        // we don't pay to serialize every AttachedFunction row.
        let attached_functions = input
            .sysdb_client
            .clone()
            .list_attached_functions(input.collection_id)
            .await?;

        let min_completion_offset = attached_functions
            .iter()
            .map(|af| af.completion_offset)
            .min();

        Ok(FetchMinAttachedFunctionCompletionOffsetOutput {
            min_completion_offset,
        })
    }
}
