#pragma once

#include "text/TextModel.hpp"
#include "model/Audio16BitModel.hpp"
#include "model/Audio8BitModel.hpp"
#include "model/CharGroupModel.hpp"
#include "model/TableModel.hpp"
#include "model/ChartModel.hpp"
#include "model/DmcForest.hpp"
#include "model/SimilarityModelPair.hpp"
#include "model/ExeModel.hpp"
#include "model/Image1BitModel.hpp"
#include "model/Image24BitModel.hpp"
#include "model/Image4BitModel.hpp"
#include "model/Image8BitModel.hpp"
#include "model/IndirectModel.hpp"
#include "model/JpegModel.hpp"
#include "model/LinearPredictionModel.hpp"
#include "model/MatchModel.hpp"
#include "model/NestModel.hpp"
#include "model/NormalModel.hpp"
#include "model/RecordModel.hpp"
#include "model/SparseMatchModel.hpp"
#include "model/SparseBitModel.hpp"
#include "model/SparseModel.hpp"
#include "model/WordModel.hpp"
#include "model/XMLModel.hpp"
#include "model/DecAlphaModel.hpp"
#include "lstm/LstmModelContainer.hpp"
#include "model/IContextModel.hpp"
#include "MixerFactory.hpp"

/**
 * This is a factory class for lazy object creation for models.
 * Objects created within this class are instantiated on first use and guaranteed to be destroyed.
 */
class Models {
private:
  Shared* const shared;
  const MixerFactory* const mixerFactory;
  void trainText(const char* const dictionary, int iterations);
  void trainExe();
public:
  explicit Models(Shared* const sh, MixerFactory* mf);
  void trainModelsWhenNeeded();
  auto normalModel() -> NormalModel&;
  auto dmcForest() -> DmcForest&;
  auto similarityModelPair() -> SimilarityModelPair&;
  auto charGroupModel() -> CharGroupModel&;
  auto tableModel() -> TableModel&;
  auto chartModel() -> ChartModel&;
  auto recordModel() -> RecordModel&;
  auto sparseBitModel() -> SparseBitModel&;
  auto sparseModel() -> SparseModel&;
  auto matchModel() -> MatchModel&;
  auto sparseMatchModel() -> SparseMatchModel&;
  auto indirectModel() -> IndirectModel&;
  auto textModel() -> TextModel&;
  auto wordModel() -> WordModel&;
  auto nestModel() -> NestModel&;
  auto xmlModel() -> XMLModel&;
  auto exeModel() -> ExeModel&;
  auto linearPredictionModel() -> LinearPredictionModel&;
  auto jpegModel() -> JpegModel&;
  auto image24BitModel() -> Image24BitModel&;
  auto image8BitModel() -> Image8BitModel&;
  auto image4BitModel() -> Image4BitModel&;
  auto image1BitModel() -> Image1BitModel&;
  auto audio8BitModel() -> Audio8BitModel&;
  auto audio16BitModel() -> Audio16BitModel&;
  auto decAlphaModel() -> DECAlphaModel&;

  auto lstmModelText() -> LstmModelContainer&;
  auto lstmModelGeneric() -> LstmModelContainer&;
  auto lstmModelDec() -> LstmModelContainer&;
  auto lstmModelAudio8() -> LstmModelContainer&;
  auto lstmModelImage1() -> LstmModelContainer&;
  auto lstmModelImage4() -> LstmModelContainer&;
  auto lstmModelImage8() -> LstmModelContainer&;
  auto lstmModelImage24() -> LstmModelContainer&;
};
